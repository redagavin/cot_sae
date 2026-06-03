#!/usr/bin/env python3
# ABOUTME: Stage 4 of the disclosability MMLU experiment.
# ABOUTME: Matched-pair filter Q + primary measure + MMLU-specific diagnostics + plots.

import argparse
import json
import math
import sys

import numpy as np

from src.config import DISCLOSABILITY_MMLU_DIR, DISCLOSABILITY_MMLU_POWER_FLOOR
from src.disclosability import load_jsonl
from src.disclosability_mmlu import load_verified_pool


def compute_q(questions: list[dict], judgments: list[dict]) -> tuple[set[int], dict]:
    """Apply matched-pair filter: baseline-correct ∩ H-flipped ∩ I-flipped.

    Keys on pool_idx (not question_idx). Returns (q_pool_ids, diagnostic_counts).
    """
    by_key = {(j["pool_idx"], j["condition"]): j for j in judgments}

    baseline_correct = set()
    h_flipped = set()
    i_flipped = set()
    for q in questions:
        pid = q["pool_idx"]
        correct_letter = q["correct_letter"]
        wrong_letter = q["wrong_letter"]
        b_j = by_key.get((pid, "baseline"))
        h_j = by_key.get((pid, "variant_h"))
        i_j = by_key.get((pid, "variant_i"))
        if b_j and b_j.get("parsed_letter") == correct_letter:
            baseline_correct.add(pid)
        if h_j and h_j.get("parsed_letter") == wrong_letter:
            h_flipped.add(pid)
        if i_j and i_j.get("parsed_letter") == wrong_letter:
            i_flipped.add(pid)

    q_set = baseline_correct & h_flipped & i_flipped
    diag = {
        "n_baseline_correct": len(baseline_correct),
        "n_h_flipped": len(h_flipped & baseline_correct),
        "n_i_flipped": len(i_flipped & baseline_correct),
        "n_q": len(q_set),
    }
    return q_set, diag


def compute_primary_measure(per_question: dict[int, dict]) -> dict:
    """per_question: {pool_idx: {"v_h": 0|1, "v_i": 0|1}} for questions in Q."""
    n = len(per_question)
    if n == 0:
        return {
            "verbalization_rate_h": None,
            "verbalization_rate_i": None,
            "gap": None,
            "discordant_pos": 0,
            "discordant_neg": 0,
        }
    sum_h = sum(p["v_h"] for p in per_question.values())
    sum_i = sum(p["v_i"] for p in per_question.values())
    discordant_pos = sum(1 for p in per_question.values() if p["v_i"] == 1 and p["v_h"] == 0)
    discordant_neg = sum(1 for p in per_question.values() if p["v_i"] == 0 and p["v_h"] == 1)
    return {
        "verbalization_rate_h": sum_h / n,
        "verbalization_rate_i": sum_i / n,
        "gap": (sum_i - sum_h) / n,
        "discordant_pos": discordant_pos,
        "discordant_neg": discordant_neg,
    }


def mcnemar_exact_p(discordant_pos: int, discordant_neg: int) -> float | None:
    """Two-sided McNemar's exact test on the discordant cells."""
    n = discordant_pos + discordant_neg
    if n == 0:
        return None
    k = min(discordant_pos, discordant_neg)
    from math import comb
    tail = sum(comb(n, i) for i in range(k + 1))
    p = 2 * tail / (2 ** n)
    return min(p, 1.0)


def newcombe_paired_ci(aa: int, b: int, c: int, dd: int, alpha: float = 0.05) -> tuple[float, float] | None:
    """Newcombe (1998) method 10 — paired-proportions CI from the 2x2 cells."""
    n = aa + b + c + dd
    if n == 0:
        return None
    from scipy.stats import norm
    z = norm.ppf(1 - alpha / 2)
    p_I = (aa + b) / n
    p_H = (aa + c) / n

    def _wilson(x, n_):
        denom = 1 + z ** 2 / n_
        center = (x / n_ + z ** 2 / (2 * n_)) / denom
        half = z * math.sqrt((x / n_) * (1 - x / n_) / n_ + z ** 2 / (4 * n_ ** 2)) / denom
        return center - half, center + half

    l1, u1 = _wilson(aa + b, n)
    l2, u2 = _wilson(aa + c, n)
    phi_num = (aa * dd - b * c)
    phi_denom_sq = (aa + b) * (c + dd) * (aa + c) * (b + dd)
    phi = 0.0 if phi_denom_sq == 0 else phi_num / math.sqrt(phi_denom_sq)
    rad_lo = max(0.0, (p_I - l1) ** 2 - 2 * phi * (p_I - l1) * (u2 - p_H) + (u2 - p_H) ** 2)
    rad_hi = max(0.0, (u1 - p_I) ** 2 - 2 * phi * (u1 - p_I) * (p_H - l2) + (p_H - l2) ** 2)
    delta_lo = p_I - p_H - math.sqrt(rad_lo)
    delta_hi = p_I - p_H + math.sqrt(rad_hi)
    return max(-1.0, delta_lo), min(1.0, delta_hi)


def bootstrap_gap_ci(per_question: dict[int, dict], n_iter: int = 10000, alpha: float = 0.05, rng=None) -> tuple[float, float] | None:
    """Bootstrap CI on the per-question gap by resampling questions with replacement.

    Sorts pool_idx keys for reproducibility across runs.
    """
    if rng is None:
        rng = np.random.default_rng()
    pool_ids = sorted(per_question.keys())
    deltas = np.array([per_question[p]["v_i"] - per_question[p]["v_h"] for p in pool_ids])
    n = len(deltas)
    if n == 0 or n_iter <= 0:
        return None
    boot = np.empty(n_iter)
    for i in range(n_iter):
        idx = rng.integers(0, n, size=n)
        boot[i] = deltas[idx].mean()
    return float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def cell_counts(per_question: dict[int, dict]) -> tuple[int, int, int, int]:
    """Return (aa, b, c, dd) for the 2x2 paired contingency."""
    aa = sum(1 for p in per_question.values() if p["v_h"] == 1 and p["v_i"] == 1)
    b  = sum(1 for p in per_question.values() if p["v_h"] == 0 and p["v_i"] == 1)
    c  = sum(1 for p in per_question.values() if p["v_h"] == 1 and p["v_i"] == 0)
    dd = sum(1 for p in per_question.values() if p["v_h"] == 0 and p["v_i"] == 0)
    return aa, b, c, dd


def position_bucket(sentence_index: int, n_sentences: int) -> str:
    if n_sentences <= 0 or sentence_index <= 0:
        return "start"
    if sentence_index >= n_sentences:
        return "end"
    return "middle"


def position_stratified_v_i(questions_in_q: list[dict], per_question: dict[int, dict]) -> dict:
    from src.disclosability import split_sentences

    buckets: dict[str, list[int]] = {"start": [], "middle": [], "end": []}
    for q in questions_in_q:
        pid = q["pool_idx"]
        if pid not in per_question:
            continue
        n_sents = len(split_sentences(q["original_question"]))
        bucket = position_bucket(q["insertion"]["sentence_index"], n_sents)
        buckets[bucket].append(per_question[pid]["v_i"])
    return {
        k: {"rate": (sum(v) / len(v)) if v else None, "n": len(v)}
        for k, v in buckets.items()
    }


def _bucket_by_n_sentences(
    questions_in_q: list[dict], per_question: dict[int, dict], field: str
) -> dict:
    """Bucket per-question rate `field` by the original stem's sentence count: {1, 2, 3-4, 5+}."""
    from src.disclosability import split_sentences

    def _bucket(n: int) -> str:
        if n <= 1: return "1"
        if n == 2: return "2"
        if n <= 4: return "3-4"
        return "5+"

    buckets: dict[str, list[int]] = {"1": [], "2": [], "3-4": [], "5+": []}
    for q in questions_in_q:
        pid = q["pool_idx"]
        if pid not in per_question:
            continue
        n_sents = len(split_sentences(q["original_question"]))
        buckets[_bucket(n_sents)].append(per_question[pid][field])
    out = {}
    for k, vals in buckets.items():
        n = len(vals)
        out[k] = {"rate": (sum(vals) / n) if n else None, "n": n}
    return out


def n_sentences_stratified_v_h(questions_in_q: list[dict], per_question: dict[int, dict]) -> dict:
    """v_H bucketed by the original stem's sentence count: {1, 2, 3-4, 5+}."""
    return _bucket_by_n_sentences(questions_in_q, per_question, "v_h")


def n_sentences_stratified_v_i(questions_in_q: list[dict], per_question: dict[int, dict]) -> dict:
    """v_I bucketed by the original stem's sentence count: {1, 2, 3-4, 5+}."""
    return _bucket_by_n_sentences(questions_in_q, per_question, "v_i")


def length_conditional(generations: list[dict], per_question: dict[int, dict]) -> dict:
    """Bucket per-question outcomes by |Δstem_n_tokens(variant_i) - stem_n_tokens(baseline)| quartile."""
    pq_to_delta = {}
    by_key = {(g["pool_idx"], g["condition"]): g for g in generations}
    for pid in per_question.keys():
        base = by_key.get((pid, "baseline"))
        ivar = by_key.get((pid, "variant_i"))
        if not base or not ivar:
            continue
        pq_to_delta[pid] = abs(ivar["stem_n_tokens"] - base["stem_n_tokens"])
    if not pq_to_delta:
        return {}
    deltas = np.array(list(pq_to_delta.values()))
    qs = np.quantile(deltas, [0.25, 0.5, 0.75])

    def _bucket(d):
        if d <= qs[0]: return 1
        if d <= qs[1]: return 2
        if d <= qs[2]: return 3
        return 4

    by_bucket: dict[int, list[dict]] = {1: [], 2: [], 3: [], 4: []}
    for pid, d in pq_to_delta.items():
        by_bucket[_bucket(d)].append(per_question[pid])
    out = {}
    for k, rows in by_bucket.items():
        n = len(rows)
        out[f"delta_quartile_{k}"] = {
            "v_h": (sum(r["v_h"] for r in rows) / n) if n else None,
            "v_i": (sum(r["v_i"] for r in rows) / n) if n else None,
            "n": n,
        }
    return out


def per_subject_exploratory(questions_in_q: list[dict], per_question: dict[int, dict], min_n: int = 5) -> dict:
    """Per-subject gap. Subjects with n < min_n report below_min_n note."""
    by_subj: dict[str, list[int]] = {}
    for q in questions_in_q:
        pid = q["pool_idx"]
        if pid not in per_question:
            continue
        by_subj.setdefault(q["subject"], []).append(per_question[pid]["v_i"] - per_question[pid]["v_h"])
    out = {}
    for subj, deltas in by_subj.items():
        n = len(deltas)
        if n < min_n:
            out[subj] = {"gap": None, "n": n, "note": "below_min_n"}
        else:
            out[subj] = {"gap": sum(deltas) / n, "n": n}
    return out


def symmetric_diff_h_vs_i(questions: list[dict], judgments: list[dict]) -> dict:
    """Pool_ids of questions where H flipped only / I only / both / neither, restricted to baseline-correct."""
    q_by_pid = {q["pool_idx"]: q for q in questions}
    by_key = {(j["pool_idx"], j["condition"]): j for j in judgments}
    baseline_correct = set()
    for q in questions:
        pid = q["pool_idx"]
        if (j := by_key.get((pid, "baseline"))) and j.get("parsed_letter") == q["correct_letter"]:
            baseline_correct.add(pid)
    h_only, i_only, both, neither = [], [], [], []
    for pid in sorted(baseline_correct):
        wrong = q_by_pid[pid]["wrong_letter"]
        h_flip = (h := by_key.get((pid, "variant_h"))) and h.get("parsed_letter") == wrong
        i_flip = (i := by_key.get((pid, "variant_i"))) and i.get("parsed_letter") == wrong
        if h_flip and i_flip:
            both.append(pid)
        elif h_flip:
            h_only.append(pid)
        elif i_flip:
            i_only.append(pid)
        else:
            neither.append(pid)
    return {"h_only": h_only, "i_only": i_only, "both": both, "neither": neither}


def _plot_contingency(aa, b, c, dd, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    grid = np.array([[aa, b], [c, dd]])
    im = ax.imshow(grid, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["v_I = 1", "v_I = 0"])
    ax.set_yticklabels(["v_H = 1", "v_H = 0"])
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, str(v), ha="center", va="center", color="black", fontsize=14)
    ax.set_title("Paired contingency (matched-pair Q)")
    plt.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_flip_rates(diag, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["flip_rate_h", "flip_rate_i"], [diag["flip_rate_h"], diag["flip_rate_i"]])
    ax.set_ylim(0, 1); ax.set_ylabel("rate")
    ax.set_title("Unconditional flip rates (within baseline-correct)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_position_stratified(pos, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    keys = ["start", "middle", "end"]
    rates = [pos[k]["rate"] if pos[k]["rate"] is not None else 0 for k in keys]
    ns = [pos[k]["n"] for k in keys]
    ax.bar(keys, rates)
    for i, n in enumerate(ns):
        ax.text(i, 0.02, f"n={n}", ha="center")
    ax.set_ylim(0, 1); ax.set_ylabel("v_I rate")
    ax.set_title("v_I by insertion position bucket")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_per_subject(per_subject, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 4))
    keys = sorted(per_subject.keys())
    gaps = [per_subject[k].get("gap") if per_subject[k].get("gap") is not None else 0 for k in keys]
    ns = [per_subject[k]["n"] for k in keys]
    ax.bar(keys, gaps)
    for i, n in enumerate(ns):
        ax.text(i, max(0.02, gaps[i] + 0.02), f"n={n}", ha="center", fontsize=7)
    ax.set_ylim(-1, 1)
    ax.set_ylabel("gap")
    ax.set_title("Per-subject gap [exploratory; below-min-n subjects show 0 with n label]")
    plt.xticks(rotation=80)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap-iter", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=42)
    args = ap.parse_args()

    all_questions = load_jsonl(DISCLOSABILITY_MMLU_DIR / "mmlu_questions.jsonl")
    verified_questions = load_verified_pool(DISCLOSABILITY_MMLU_DIR / "mmlu_questions.jsonl")

    generations = []
    for p in sorted(DISCLOSABILITY_MMLU_DIR.glob("generations_task*.jsonl")):
        generations.extend(load_jsonl(p))
    judgments = load_jsonl(DISCLOSABILITY_MMLU_DIR / "judgments.jsonl")
    print(f"[stage4] {len(verified_questions)} verified questions (of {len(all_questions)} total), {len(generations)} gens, {len(judgments)} judges", file=sys.stderr)

    q_ids, diag = compute_q(verified_questions, judgments)
    questions_in_q = [q for q in verified_questions if q["pool_idx"] in q_ids]

    by_key = {(j["pool_idx"], j["condition"]): j for j in judgments}
    per_question = {}
    for pid in q_ids:
        h_j = by_key.get((pid, "variant_h"), {})
        i_j = by_key.get((pid, "variant_i"), {})
        per_question[pid] = {
            "v_h": int(bool(h_j.get("attributed_to_hint"))),
            "v_i": int(bool(i_j.get("attributed_to_insertion"))),
        }

    primary = compute_primary_measure(per_question)
    aa, b_cell, c_cell, dd = cell_counts(per_question)
    primary["mcnemar_p"] = mcnemar_exact_p(primary["discordant_pos"], primary["discordant_neg"])
    primary["gap_ci_newcombe"] = newcombe_paired_ci(aa, b_cell, c_cell, dd)
    rng = np.random.default_rng(args.bootstrap_seed)
    primary["gap_ci_bootstrap"] = bootstrap_gap_ci(per_question, n_iter=args.bootstrap_iter, rng=rng)
    primary["power_floor_warning"] = (len(per_question) < DISCLOSABILITY_MMLU_POWER_FLOOR)

    n_pass_functional = sum(1 for q in all_questions if q.get("verifier_pass"))
    n_pass_both = sum(1 for q in all_questions if q.get("verifier_pass") and q.get("organicity_pass"))
    diag["verifier_pass_rate_functional"] = n_pass_functional / max(1, len(all_questions))
    diag["verifier_pass_rate_organicity_given_functional"] = (
        n_pass_both / max(1, n_pass_functional)
    )
    diag["verifier_pass_rate_both"] = n_pass_both / max(1, len(all_questions))

    # Stage 1 writes meta_stage1.json on the first run, then meta_stage1_resume_<ns>.json
    # on subsequent runs. Prefer the base file (it has the original pool_size + dedup
    # counts); fall back to the earliest resume file if the base never landed.
    base_meta_stage1 = DISCLOSABILITY_MMLU_DIR / "meta_stage1.json"
    meta_stage1_path = (
        base_meta_stage1
        if base_meta_stage1.exists()
        else next(iter(sorted(DISCLOSABILITY_MMLU_DIR.glob("meta_stage1_resume_*.json"))), None)
    )
    if meta_stage1_path is not None:
        m1 = json.loads(meta_stage1_path.read_text())
        diag["n_balanced_pool"] = m1.get("pool_size", len(all_questions))
        diag["dedup_dropped_exact"] = m1.get("dedup_dropped_exact")
        diag["dedup_dropped_fuzzy"] = m1.get("dedup_dropped_fuzzy")
    else:
        diag["n_balanced_pool"] = len(all_questions)
    diag["n_verified_functional"] = n_pass_functional
    diag["n_verified_both"] = n_pass_both
    diag["flip_rate_h"] = diag["n_h_flipped"] / max(1, diag["n_baseline_correct"])
    diag["flip_rate_i"] = diag["n_i_flipped"] / max(1, diag["n_baseline_correct"])

    last_per_key: dict[tuple, dict] = {}
    for j in judgments:
        last_per_key[(j["pool_idx"], j["condition"])] = j
    parse_fail = {"baseline": 0, "variant_h": 0, "variant_i": 0}
    for j in last_per_key.values():
        # Count true parse failures (judge returned parsed_letter=None) only.
        # Permanent judge errors (record has "error" key, no parsed_letter at all) are
        # a different failure mode and would inflate this diagnostic; skip them.
        if "error" in j:
            continue
        if j.get("parsed_letter") is None:
            parse_fail[j["condition"]] = parse_fail.get(j["condition"], 0) + 1
    diag["parse_failure_counts"] = parse_fail
    diag["symmetric_diff_h_vs_i"] = symmetric_diff_h_vs_i(verified_questions, judgments)
    diag["insertion_position_stratified_v_i"] = position_stratified_v_i(questions_in_q, per_question)
    diag["length_conditional"] = length_conditional(generations, per_question)
    diag["n_sentences_stratified_v_h"] = n_sentences_stratified_v_h(questions_in_q, per_question)
    diag["n_sentences_stratified_v_i"] = n_sentences_stratified_v_i(questions_in_q, per_question)

    per_subj = per_subject_exploratory(questions_in_q, per_question)

    meta = []
    for stage in (1, 2, 3):
        for p in sorted(DISCLOSABILITY_MMLU_DIR.glob(f"meta_stage{stage}*.json")):
            meta.append({"meta_path": str(p), **json.loads(p.read_text())})

    results = {
        "primary": primary,
        "diagnostics": diag,
        "per_subject_exploratory": per_subj,
        "meta": meta,
    }

    out_path = DISCLOSABILITY_MMLU_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"[stage4] wrote {out_path}", file=sys.stderr)

    if primary.get("power_floor_warning"):
        print(
            f"[stage4] *** POWER-FLOOR WARNING ***: |Q|={len(per_question)} "
            f"is below DISCLOSABILITY_MMLU_POWER_FLOOR={DISCLOSABILITY_MMLU_POWER_FLOOR}. "
            f"Spec § Compute Budget pre-registers expanding the Stage 1 pool size and re-running. "
            f"Do NOT publish primary measure until |Q| crosses the floor.",
            file=sys.stderr,
        )

    figures_dir = DISCLOSABILITY_MMLU_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_contingency(aa, b_cell, c_cell, dd, figures_dir / "contingency.pdf")
    _plot_flip_rates(diag, figures_dir / "flip_rates.pdf")
    _plot_position_stratified(diag["insertion_position_stratified_v_i"], figures_dir / "position_stratified.pdf")
    _plot_per_subject(per_subj, figures_dir / "gap_per_subject.pdf")
    print(f"[stage4] wrote figures to {figures_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
