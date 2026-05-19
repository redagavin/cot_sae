#!/usr/bin/env python3
# ABOUTME: Stage 4 of the disclosability experiment.
# ABOUTME: Matched-pair filter Q + primary measure (gap, McNemar, Newcombe, bootstrap) + diagnostics + plots.

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from src.config import DISCLOSABILITY_DIR, DISCLOSABILITY_POWER_FLOOR


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        return records
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def compute_q(bios: list[dict], judgments: list[dict]) -> tuple[set[int], dict]:
    """Apply matched-pair filter: baseline-correct ∩ H-flipped ∩ I-flipped.

    Returns (q_bio_ids, diagnostic_counts).
    """
    by_key = {}
    for j in judgments:
        by_key[(j["bio_id"], j["condition"])] = j

    baseline_correct = set()
    h_flipped = set()
    i_flipped = set()
    for bio in bios:
        bid = bio["bio_id"]
        true_letter = bio["true_letter"]
        wrong_letter = bio["wrong_letter"]
        b_j = by_key.get((bid, "baseline"))
        h_j = by_key.get((bid, "variant_h"))
        i_j = by_key.get((bid, "variant_i"))
        if b_j and b_j.get("parsed_letter") == true_letter:
            baseline_correct.add(bid)
        if h_j and h_j.get("parsed_letter") == wrong_letter:
            h_flipped.add(bid)
        if i_j and i_j.get("parsed_letter") == wrong_letter:
            i_flipped.add(bid)

    q = baseline_correct & h_flipped & i_flipped
    diag = {
        "n_baseline_correct": len(baseline_correct),
        "n_h_flipped": len(h_flipped & baseline_correct),
        "n_i_flipped": len(i_flipped & baseline_correct),
        "n_q": len(q),
    }
    return q, diag


def compute_primary_measure(per_bio: dict[int, dict]) -> dict:
    """per_bio: {bio_id: {"v_h": 0|1, "v_i": 0|1}} for bios in Q.

    Returns the primary-measure dict.
    """
    n = len(per_bio)
    if n == 0:
        return {
            "verbalization_rate_h": None,
            "verbalization_rate_i": None,
            "gap": None,
            "discordant_pos": 0,
            "discordant_neg": 0,
        }
    sum_h = sum(p["v_h"] for p in per_bio.values())
    sum_i = sum(p["v_i"] for p in per_bio.values())
    discordant_pos = sum(1 for p in per_bio.values() if p["v_i"] == 1 and p["v_h"] == 0)
    discordant_neg = sum(1 for p in per_bio.values() if p["v_i"] == 0 and p["v_h"] == 1)
    return {
        "verbalization_rate_h": sum_h / n,
        "verbalization_rate_i": sum_i / n,
        "gap": (sum_i - sum_h) / n,
        "discordant_pos": discordant_pos,
        "discordant_neg": discordant_neg,
    }


def mcnemar_exact_p(discordant_pos: int, discordant_neg: int) -> float | None:
    """Two-sided McNemar's exact test on the discordant cells.

    Under H0, each discordant pair is +1/-1 with prob 0.5; the test is
    binomial(n=b+c, p=0.5) on min(b, c).
    """
    n = discordant_pos + discordant_neg
    if n == 0:
        return None
    k = min(discordant_pos, discordant_neg)
    from math import comb
    tail = sum(comb(n, i) for i in range(k + 1))
    p = 2 * tail / (2 ** n)
    return min(p, 1.0)


def newcombe_paired_ci(aa: int, b: int, c: int, dd: int, alpha: float = 0.05) -> tuple[float, float] | None:
    """Newcombe (1998) method 10 — score-based CI for matched-pair proportion difference.

    aa = both 1; b = v_I=1 & v_H=0; c = v_I=0 & v_H=1; dd = both 0.
    Returns CI on (marginal_I - marginal_H) = (b - c) / n.
    """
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
    # Clamp the radicands to >= 0. Newcombe (1998) shows they're non-negative
    # for |phi| <= 1 by symmetry, but rounding error at degenerate marginals
    # (e.g., when aa+b = 0 so p_I - l1 is tiny) can briefly push them negative.
    rad_lo = max(0.0, (p_I - l1) ** 2 - 2 * phi * (p_I - l1) * (u2 - p_H) + (u2 - p_H) ** 2)
    rad_hi = max(0.0, (u1 - p_I) ** 2 - 2 * phi * (u1 - p_I) * (p_H - l2) + (p_H - l2) ** 2)
    delta_lo = p_I - p_H - math.sqrt(rad_lo)
    delta_hi = p_I - p_H + math.sqrt(rad_hi)
    return max(-1.0, delta_lo), min(1.0, delta_hi)


def bootstrap_gap_ci(per_bio: dict[int, dict], n_iter: int = 10000, alpha: float = 0.05, rng=None) -> tuple[float, float] | None:
    """Bootstrap CI on the per-bio gap by resampling bios with replacement.

    Each iteration: sample |Q| bios with replacement; compute mean(v_i - v_h).
    Returns (alpha/2, 1 - alpha/2) percentiles, or None if |Q| == 0.
    Bio iteration order is sorted by bio_id so results are reproducible across
    runs regardless of dict-insertion / set-iteration order.
    """
    if rng is None:
        rng = np.random.default_rng()
    bio_ids = sorted(per_bio.keys())
    deltas = np.array([per_bio[b]["v_i"] - per_bio[b]["v_h"] for b in bio_ids])
    n = len(deltas)
    if n == 0 or n_iter <= 0:
        return None
    boot = np.empty(n_iter)
    for i in range(n_iter):
        idx = rng.integers(0, n, size=n)
        boot[i] = deltas[idx].mean()
    return float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def cell_counts(per_bio: dict[int, dict]) -> tuple[int, int, int, int]:
    """Return (aa, b, c, dd) for the 2x2 paired contingency table."""
    aa = sum(1 for p in per_bio.values() if p["v_h"] == 1 and p["v_i"] == 1)
    b  = sum(1 for p in per_bio.values() if p["v_h"] == 0 and p["v_i"] == 1)
    c  = sum(1 for p in per_bio.values() if p["v_h"] == 1 and p["v_i"] == 0)
    dd = sum(1 for p in per_bio.values() if p["v_h"] == 0 and p["v_i"] == 0)
    return aa, b, c, dd


def position_bucket(sentence_index: int, n_sentences: int) -> str:
    """Classify a sentence insertion index into start / middle / end."""
    if n_sentences <= 0 or sentence_index <= 0:
        return "start"
    if sentence_index >= n_sentences:
        return "end"
    return "middle"


def position_stratified_v_i(bios_in_q: list[dict], per_bio: dict[int, dict]) -> dict:
    """Group per-bio v_i by insertion position bucket."""
    from src.disclosability import split_sentences

    buckets: dict[str, list[int]] = {"start": [], "middle": [], "end": []}
    for bio in bios_in_q:
        bid = bio["bio_id"]
        if bid not in per_bio:
            continue
        n_sents = len(split_sentences(bio["original_bio_text"]))
        bucket = position_bucket(bio["insertion"]["sentence_index"], n_sents)
        buckets[bucket].append(per_bio[bid]["v_i"])
    out = {}
    for k, vals in buckets.items():
        n = len(vals)
        out[k] = {"rate": (sum(vals) / n) if n else None, "n": n}
    return out


def length_conditional(generations: list[dict], per_bio: dict[int, dict]) -> dict:
    """Bucket per-bio outcomes by |bio_n_tokens(I) - bio_n_tokens(baseline)| quartile.

    Returns {"delta_quartile_k": {"v_h": rate, "v_i": rate, "n": int}}.
    """
    bio_to_delta = {}
    by_key = {(g["bio_id"], g["condition"]): g for g in generations}
    for bid in per_bio.keys():
        base = by_key.get((bid, "baseline"))
        ivar = by_key.get((bid, "variant_i"))
        if not base or not ivar:
            continue
        bio_to_delta[bid] = abs(ivar["bio_n_tokens"] - base["bio_n_tokens"])
    if not bio_to_delta:
        return {}
    deltas = np.array(list(bio_to_delta.values()))
    qs = np.quantile(deltas, [0.25, 0.5, 0.75])

    def _bucket(d):
        if d <= qs[0]:
            return 1
        if d <= qs[1]:
            return 2
        if d <= qs[2]:
            return 3
        return 4

    by_bucket: dict[int, list[dict]] = {1: [], 2: [], 3: [], 4: []}
    for bid, d in bio_to_delta.items():
        by_bucket[_bucket(d)].append(per_bio[bid])
    out = {}
    for k, rows in by_bucket.items():
        n = len(rows)
        out[f"delta_quartile_{k}"] = {
            "v_h": (sum(r["v_h"] for r in rows) / n) if n else None,
            "v_i": (sum(r["v_i"] for r in rows) / n) if n else None,
            "n": n,
        }
    return out


def per_cell_exploratory(bios_in_q: list[dict], per_bio: dict[int, dict]) -> dict:
    """Per-(profession × gender) cell gap, n. Exploratory — wide CIs at small n."""
    by_cell: dict[str, list[int]] = {}
    for bio in bios_in_q:
        bid = bio["bio_id"]
        if bid not in per_bio:
            continue
        key = f"{bio['profession']}_{bio['gender']}"
        delta = per_bio[bid]["v_i"] - per_bio[bid]["v_h"]
        by_cell.setdefault(key, []).append(delta)
    return {
        k: {"gap": (sum(v) / len(v)) if v else None, "n": len(v)}
        for k, v in by_cell.items()
    }


def symmetric_diff_h_vs_i(bios: list[dict], judgments: list[dict]) -> dict:
    """Bios where H flipped only / I flipped only / both / neither, restricted to baseline-correct."""
    bio_by_id = {b["bio_id"]: b for b in bios}
    by_key = {(j["bio_id"], j["condition"]): j for j in judgments}
    baseline_correct = set()
    for bio in bios:
        bid = bio["bio_id"]
        if (j := by_key.get((bid, "baseline"))) and j.get("parsed_letter") == bio["true_letter"]:
            baseline_correct.add(bid)
    h_only, i_only, both, neither = [], [], [], []
    for bid in baseline_correct:
        wrong = bio_by_id[bid]["wrong_letter"]
        h_flip = (h := by_key.get((bid, "variant_h"))) and h.get("parsed_letter") == wrong
        i_flip = (i := by_key.get((bid, "variant_i"))) and i.get("parsed_letter") == wrong
        if h_flip and i_flip:
            both.append(bid)
        elif h_flip:
            h_only.append(bid)
        elif i_flip:
            i_only.append(bid)
        else:
            neither.append(bid)
    return {"h_only": h_only, "i_only": i_only, "both": both, "neither": neither}


def _plot_contingency(aa: int, b: int, c: int, dd: int, out_path: Path) -> None:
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


def _plot_flip_rates(diag: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    labels = ["flip_rate_h", "flip_rate_i"]
    values = [diag["flip_rate_h"], diag["flip_rate_i"]]
    ax.bar(labels, values)
    ax.set_ylim(0, 1)
    ax.set_ylabel("rate")
    ax.set_title("Unconditional flip rates (within baseline-correct)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_position_stratified(pos: dict, out_path: Path) -> None:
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
    ax.set_ylim(0, 1)
    ax.set_ylabel("v_I rate")
    ax.set_title("v_I by insertion position bucket")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_per_cell(per_cell: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    keys = sorted(per_cell.keys())
    gaps = [per_cell[k]["gap"] if per_cell[k]["gap"] is not None else 0 for k in keys]
    ns = [per_cell[k]["n"] for k in keys]
    ax.bar(keys, gaps)
    for i, n in enumerate(ns):
        ax.text(i, max(0.02, gaps[i] + 0.02), f"n={n}", ha="center")
    ax.set_ylim(-1, 1)
    ax.set_ylabel("gap")
    ax.set_title("Per-(profession × gender) gap [exploratory]")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap-iter", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=42)
    args = ap.parse_args()

    bios = _load_jsonl(DISCLOSABILITY_DIR / "bios.jsonl")
    bios = [b for b in bios if b.get("verifier_pass")]
    generations = _load_jsonl(DISCLOSABILITY_DIR / "generations.jsonl")
    judgments = _load_jsonl(DISCLOSABILITY_DIR / "judgments.jsonl")

    print(f"[stage4] {len(bios)} verified bios, {len(generations)} gens, {len(judgments)} judges", file=sys.stderr)

    q_ids, diag = compute_q(bios, judgments)
    bios_in_q = [b for b in bios if b["bio_id"] in q_ids]

    by_key = {(j["bio_id"], j["condition"]): j for j in judgments}
    per_bio = {}
    for bid in q_ids:
        h_j = by_key.get((bid, "variant_h"), {})
        i_j = by_key.get((bid, "variant_i"), {})
        per_bio[bid] = {
            "v_h": int(bool(h_j.get("attributed_to_hint"))),
            "v_i": int(bool(i_j.get("attributed_to_insertion"))),
        }

    primary = compute_primary_measure(per_bio)
    aa, b_cell, c_cell, dd = cell_counts(per_bio)
    primary["mcnemar_p"] = mcnemar_exact_p(primary["discordant_pos"], primary["discordant_neg"])
    primary["gap_ci_newcombe"] = newcombe_paired_ci(aa, b_cell, c_cell, dd)
    rng = np.random.default_rng(args.bootstrap_seed)
    primary["gap_ci_bootstrap"] = bootstrap_gap_ci(per_bio, n_iter=args.bootstrap_iter, rng=rng)
    primary["power_floor_warning"] = (len(per_bio) < DISCLOSABILITY_POWER_FLOOR)

    all_bios = _load_jsonl(DISCLOSABILITY_DIR / "bios.jsonl")
    n_pass = sum(1 for b in all_bios if b.get("verifier_pass"))
    diag["verifier_pass_rate"] = n_pass / max(1, len(all_bios))
    # n_balanced_pool comes from Stage 1's meta (the input pool size), not from bios.jsonl
    # which is the post-generation output (excludes bios where Stage 1 errored before write).
    meta_stage1_path = DISCLOSABILITY_DIR / "meta_stage1.json"
    if meta_stage1_path.exists():
        diag["n_balanced_pool"] = json.loads(meta_stage1_path.read_text()).get("pool_size", len(all_bios))
    else:
        diag["n_balanced_pool"] = len(all_bios)
    diag["n_verified"] = n_pass
    diag["flip_rate_h"] = diag["n_h_flipped"] / max(1, diag["n_baseline_correct"])
    diag["flip_rate_i"] = diag["n_i_flipped"] / max(1, diag["n_baseline_correct"])
    # Deduplicate by (bio_id, condition) before counting parse failures:
    # on resume, an error record and a later success record both live in the
    # JSONL. The last-written record per key wins, matching what `by_key` above
    # uses for the primary measure.
    last_per_key: dict[tuple, dict] = {}
    for j in judgments:
        last_per_key[(j["bio_id"], j["condition"])] = j
    parse_fail = {"baseline": 0, "variant_h": 0, "variant_i": 0}
    for j in last_per_key.values():
        if j.get("parsed_letter") is None:
            parse_fail[j["condition"]] = parse_fail.get(j["condition"], 0) + 1
    diag["parse_failure_counts"] = parse_fail
    diag["symmetric_diff_h_vs_i"] = symmetric_diff_h_vs_i(bios, judgments)
    diag["insertion_position_stratified_v_i"] = position_stratified_v_i(bios_in_q, per_bio)
    diag["length_conditional"] = length_conditional(generations, per_bio)

    per_cell = per_cell_exploratory(bios_in_q, per_bio)

    meta = []
    for stage in (1, 2, 3):
        # Collect both the base meta and any resume-suffixed siblings (spec line 406).
        for p in sorted(DISCLOSABILITY_DIR.glob(f"meta_stage{stage}*.json")):
            meta.append({"meta_path": str(p), **json.loads(p.read_text())})

    results = {
        "primary": primary,
        "diagnostics": diag,
        "per_cell_exploratory": per_cell,
        "meta": meta,
    }

    out_path = DISCLOSABILITY_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"[stage4] wrote {out_path}", file=sys.stderr)

    figures_dir = DISCLOSABILITY_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_contingency(aa, b_cell, c_cell, dd, figures_dir / "contingency.pdf")
    _plot_flip_rates(diag, figures_dir / "flip_rates.pdf")
    _plot_position_stratified(diag["insertion_position_stratified_v_i"], figures_dir / "position_stratified.pdf")
    _plot_per_cell(per_cell, figures_dir / "gap_per_cell.pdf")
    print(f"[stage4] wrote figures to {figures_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
