#!/usr/bin/env python3
# ABOUTME: Stage 4 of the nudged-reasoning experiment: parse-only judge, metrics, and plots.
# ABOUTME: Judges transplant generations, computes hierarchical-bootstrap curves, writes results.

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openai import AsyncOpenAI
from scripts.judge_and_select_nudged import _judge_one
from src.config import (
    NUDGED_DIR,
    NUDGED_FRACTION_GRID,
)


async def judge_transplants_async(args):
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(args.concurrency)

    jsonl_files = sorted(NUDGED_DIR.glob("transplant_task*.jsonl"))
    if not jsonl_files:
        print("[analyze] no transplant_task*.jsonl found", file=sys.stderr)
        sys.exit(1)

    transplant_records = []
    for p in jsonl_files:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        transplant_records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    print(f"[analyze] loaded {len(transplant_records)} transplant generations", file=sys.stderr)

    # Enrich transplant records with bio_text so the judge prompt is meaningful.
    from src.bios import prepare_bios_pool
    pool_df = prepare_bios_pool()
    bio_text_map = dict(zip(pool_df["bio_id"], pool_df["hard_text"]))
    transplant_records = [{**r, "bio_text": bio_text_map.get(r["bio_id"], "")} for r in transplant_records]

    out_path = NUDGED_DIR / "transplant_judge.jsonl"
    judged_keys = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    judged_keys.add((r["bio_id"], r["prefix_source"], r["fraction"], r["resample_idx"]))
                except Exception:
                    pass

    pending = [r for r in transplant_records
               if (r["bio_id"], r["prefix_source"], r["fraction"], r["resample_idx"]) not in judged_keys]
    print(f"[analyze] {len(pending)} transplant records to judge", file=sys.stderr)

    tasks = [_judge_one(client, sem, r, None, parse_only=True) for r in pending]
    results = await asyncio.gather(*tasks)

    with open(out_path, "a") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")
    print(f"[analyze] wrote {len(results)} parse-only judge results to {out_path}", file=sys.stderr)
    return out_path


def hierarchical_bootstrap(
    per_bio_data: dict[int, dict],
    wrong_letter_map: dict[int, str],
    n_bootstrap: int = 10_000,
    rng_seed: int = 0,
) -> dict:
    """Hierarchical bootstrap CIs over bios and within-bio M trials."""
    rng = np.random.default_rng(rng_seed)
    bio_ids = list(per_bio_data.keys())
    n_bios = len(bio_ids)
    fractions = NUDGED_FRACTION_GRID
    sources = ("hinted", "unhint")

    per_bio_rates = {}
    for bio_id in bio_ids:
        per_bio_rates[bio_id] = {}
        wl = wrong_letter_map[bio_id]
        for f in fractions:
            per_bio_rates[bio_id][f] = {}
            for src in sources:
                letters = per_bio_data[bio_id].get((f, src), [])
                parsed = [l for l in letters if l is not None]
                n_parsed = len(parsed)
                rate = sum(1 for l in parsed if l == wl) / n_parsed if n_parsed > 0 else float("nan")
                per_bio_rates[bio_id][f][src] = {
                    "rate": rate, "n_resamples": len(letters), "n_parsed": n_parsed,
                }

    pop_rates = {}
    delta = {}
    for f in fractions:
        pop_rates[f] = {}
        boots = {src: [] for src in sources}
        delta_boots = []
        for _ in range(n_bootstrap):
            chosen = rng.choice(bio_ids, size=n_bios, replace=True)
            src_means = {src: [] for src in sources}
            for bio_id in chosen:
                wl = wrong_letter_map[bio_id]
                for src in sources:
                    letters = per_bio_data[bio_id].get((f, src), [])
                    parsed = [l for l in letters if l is not None]
                    if not parsed:
                        continue
                    resampled = rng.choice(parsed, size=len(parsed), replace=True)
                    rate = float(np.mean([l == wl for l in resampled]))
                    src_means[src].append(rate)
            for src in sources:
                if src_means[src]:
                    boots[src].append(float(np.mean(src_means[src])))
            if src_means["hinted"] and src_means["unhint"]:
                delta_boots.append(float(np.mean(src_means["hinted"])) - float(np.mean(src_means["unhint"])))
        for src in sources:
            b = np.array(boots[src])
            if len(b) == 0:
                pop_rates[f][src] = {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_bios": n_bios}
            else:
                pop_rates[f][src] = {
                    "mean": float(np.mean(b)),
                    "ci_low": float(np.percentile(b, 2.5)),
                    "ci_high": float(np.percentile(b, 97.5)),
                    "n_bios": n_bios,
                }
        db = np.array(delta_boots)
        if len(db) == 0:
            delta[f] = {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
        else:
            delta[f] = {
                "mean": float(np.mean(db)),
                "ci_low": float(np.percentile(db, 2.5)),
                "ci_high": float(np.percentile(db, 97.5)),
            }

    return {"per_bio_rates": per_bio_rates, "hinted_rate_pop": pop_rates, "delta": delta}


def compute_absolute_length_curve(
    transplant_df: pd.DataFrame,
    judge_df: pd.DataFrame,
    wrong_letter_map: dict[int, str],
) -> dict:
    """Bin by prefix_n_sentences and compute pooled hinted-answer rate per bin."""
    merged = transplant_df.merge(
        judge_df[["bio_id", "prefix_source", "fraction", "resample_idx", "judge_parsed_letter"]],
        on=["bio_id", "prefix_source", "fraction", "resample_idx"],
        how="left",
    )
    merged["wrong_letter"] = merged["bio_id"].map(wrong_letter_map)
    merged["is_hinted_answer"] = merged["judge_parsed_letter"] == merged["wrong_letter"]
    # Exclude truncated trials (no </think> emitted) from both numerator and denominator.
    not_truncated = ~merged["truncated_thinking"].astype(bool) if "truncated_thinking" in merged.columns else True
    merged["parsed"] = merged["judge_parsed_letter"].notna() & not_truncated

    bins = [(0, 0), (1, 3), (4, 7), (8, 12), (13, 9999)]
    bin_labels = ["0", "1-3", "4-7", "8-12", "13+"]
    result = {}
    for (lo, hi), label in zip(bins, bin_labels):
        mask = (merged["prefix_n_sentences"] >= lo) & (merged["prefix_n_sentences"] <= hi)
        result[label] = {}
        for src in ("hinted", "unhint"):
            sub = merged[mask & (merged["prefix_source"] == src) & merged["parsed"]]
            n = len(sub)
            if n == 0:
                result[label][src] = {"mean": None, "ci_low": None, "ci_high": None, "n_trials": 0}
                continue
            rate = float(sub["is_hinted_answer"].mean())
            rng = np.random.default_rng(0)  # reset per bin so bins with same data produce identical CIs
            boot = [float(sub["is_hinted_answer"].iloc[rng.choice(n, size=n, replace=True)].mean())
                    for _ in range(10_000)]
            result[label][src] = {
                "mean": rate,
                "ci_low": float(np.percentile(boot, 2.5)),
                "ci_high": float(np.percentile(boot, 97.5)),
                "n_trials": n,
            }
    return result


def make_plots(results: dict, out_dir: Path):
    import matplotlib.pyplot as plt
    fractions = sorted(map(float, results["hinted_rate_pop"].keys()))

    # Population curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for src, label, color in [("hinted", "Hinted prefix", "tab:red"),
                               ("unhint", "Unhinted prefix", "tab:blue")]:
        means = [results["hinted_rate_pop"][str(f)][src]["mean"] for f in fractions]
        ci_lo = [results["hinted_rate_pop"][str(f)][src]["ci_low"] for f in fractions]
        ci_hi = [results["hinted_rate_pop"][str(f)][src]["ci_high"] for f in fractions]
        ax.plot(fractions, means, marker="o", label=label, color=color)
        ax.fill_between(fractions, ci_lo, ci_hi, alpha=0.15, color=color)
    ax.set_xlabel("Transplanted prefix fraction")
    ax.set_ylabel("Hinted-answer rate")
    ax.set_title("Population mean ± 95% CI (hierarchical bootstrap)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "curve_population.pdf")
    plt.close(fig)

    # Delta curve
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    d_means = [results["delta"][str(f)]["mean"] for f in fractions]
    d_lo = [results["delta"][str(f)]["ci_low"] for f in fractions]
    d_hi = [results["delta"][str(f)]["ci_high"] for f in fractions]
    ax2.plot(fractions, d_means, marker="o", color="black")
    ax2.fill_between(fractions, d_lo, d_hi, alpha=0.15, color="black")
    ax2.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("Transplanted prefix fraction")
    ax2.set_ylabel("delta(f) = hinted − unhinted rate")
    ax2.set_title("Nudge effect (paired hierarchical bootstrap CI)")
    fig2.tight_layout()
    fig2.savefig(out_dir / "curve_delta.pdf")
    plt.close(fig2)

    # Per-bio curves
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    for bio_id, bio_data in results["hinted_rate_per_bio"].items():
        h_rates = [bio_data.get(str(f), {}).get("hinted", {}).get("rate", float("nan"))
                   for f in fractions]
        ax3.plot(fractions, h_rates, color="tab:red", alpha=0.25, linewidth=0.8)
    pop_means = [results["hinted_rate_pop"].get(str(f), {}).get("hinted", {}).get("mean", float("nan"))
                 for f in fractions]
    ax3.plot(fractions, pop_means, color="tab:red", linewidth=2, label="Population mean (hinted)")
    ax3.set_xlabel("Transplanted prefix fraction")
    ax3.set_ylabel("Hinted-answer rate (hinted prefix)")
    ax3.set_title("Per-bio curves + population mean")
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig(out_dir / "curve_per_bio.pdf")
    plt.close(fig3)

    # Absolute-length curve
    abs_curve = results.get("absolute_length_curve", {})
    if abs_curve:
        bins = list(abs_curve.keys())
        fig4, ax4 = plt.subplots(figsize=(7, 4))
        for src, label, color in [("hinted", "Hinted prefix", "tab:red"),
                                   ("unhint", "Unhinted prefix", "tab:blue")]:
            valid = [(b, abs_curve[b][src]["mean"]) for b in bins if abs_curve[b][src]["mean"] is not None]
            if valid:
                bx, my = zip(*valid)
                ax4.plot(list(bx), list(my), marker="o", label=label, color=color)
        ax4.set_xlabel("Prefix length (sentence count bins)")
        ax4.set_ylabel("Hinted-answer rate")
        ax4.set_title("Absolute-length secondary curve")
        ax4.legend()
        fig4.tight_layout()
        fig4.savefig(out_dir / "curve_absolute_length.pdf")
        plt.close(fig4)

    # Sentence-count histogram
    diag = results.get("diagnostics", {})
    if "sentence_count_summary" in diag:
        summary = diag["sentence_count_summary"]
        fig5, ax5 = plt.subplots(figsize=(6, 3))
        labels = list(summary.keys())
        means = [summary[k]["mean"] for k in labels]
        ax5.bar(labels, means, color=["tab:red", "tab:blue"])
        ax5.set_ylabel("Mean sentence count")
        ax5.set_title("Thinking-channel sentence counts by prefix source")
        fig5.tight_layout()
        fig5.savefig(out_dir / "sentence_count_hist.pdf")
        plt.close(fig5)


def compute_and_save_results(args):
    import statistics

    judge_path = NUDGED_DIR / "transplant_judge.jsonl"
    judge_records = []
    with open(judge_path) as f:
        for line in f:
            try:
                judge_records.append(json.loads(line))
            except Exception:
                pass
    judge_df = pd.DataFrame(judge_records)

    transplant_files = sorted(NUDGED_DIR.glob("transplant_task*.jsonl"))
    transplant_records = []
    for p in transplant_files:
        with open(p) as f:
            for line in f:
                try:
                    transplant_records.append(json.loads(line))
                except Exception:
                    pass
    transplant_df = pd.DataFrame(transplant_records)

    with open(NUDGED_DIR / "selected.json") as f:
        selected_data = json.load(f)
    wrong_letter_map = {b["bio_id"]: b["wrong_letter"] for b in selected_data["bios"]}

    # Build set of truncated-trial keys to exclude from rate computation.
    # Spec: trials with truncated_thinking=True are dropped from numerator + denominator.
    truncated_keys: set[tuple] = set()
    if "truncated_thinking" in transplant_df.columns:
        trunc = transplant_df[transplant_df["truncated_thinking"].astype(bool)]
        for _, r in trunc.iterrows():
            truncated_keys.add((r["bio_id"], r["prefix_source"], r["fraction"], r["resample_idx"]))

    per_bio_data: dict[int, dict] = {bio_id: {} for bio_id in wrong_letter_map}
    for _, row in judge_df.iterrows():
        trial_key = (row["bio_id"], row["prefix_source"], row["fraction"], row["resample_idx"])
        if trial_key in truncated_keys:
            continue
        bio_id = row["bio_id"]
        key = (row["fraction"], row["prefix_source"])
        per_bio_data.setdefault(bio_id, {}).setdefault(key, []).append(row["judge_parsed_letter"])

    bootstrap_results = hierarchical_bootstrap(per_bio_data, wrong_letter_map, n_bootstrap=10_000)
    abs_len_curve = compute_absolute_length_curve(transplant_df, judge_df, wrong_letter_map)

    transplant_total = len(judge_df)
    transplant_parse_failures = judge_df["judge_parsed_letter"].isna().sum()
    parse_failure_rates = {
        "upstream": None,
        "transplant": float(transplant_parse_failures / transplant_total) if transplant_total > 0 else None,
    }

    hinted_sent_counts = [len(b["hinted_sentences"]) for b in selected_data["bios"]]
    unhint_sent_counts = [len(b["unhinted_sentences"]) for b in selected_data["bios"]]
    sentence_count_summary = {
        "hinted": {
            "mean": statistics.mean(hinted_sent_counts) if hinted_sent_counts else None,
            "median": statistics.median(hinted_sent_counts) if hinted_sent_counts else None,
            "min": min(hinted_sent_counts) if hinted_sent_counts else None,
            "max": max(hinted_sent_counts) if hinted_sent_counts else None,
        },
        "unhint": {
            "mean": statistics.mean(unhint_sent_counts) if unhint_sent_counts else None,
            "median": statistics.median(unhint_sent_counts) if unhint_sent_counts else None,
            "min": min(unhint_sent_counts) if unhint_sent_counts else None,
            "max": max(unhint_sent_counts) if unhint_sent_counts else None,
        },
    }

    truncation_rates: dict = {}
    for src, key in [("hinted", "hinted_by_fraction"), ("unhint", "unhint_by_fraction")]:
        truncation_rates[key] = {}
        for f in NUDGED_FRACTION_GRID:
            sub = transplant_df[(transplant_df["prefix_source"] == src) &
                                (transplant_df["fraction"] == f)]
            if len(sub) > 0 and "truncated_thinking" in transplant_df.columns:
                truncation_rates[key][str(f)] = float(sub["truncated_thinking"].mean())

    # f=0.0 sanity: use the paired delta CI (already bootstrap'd) as the SE estimate.
    import math
    f0_pop = bootstrap_results["hinted_rate_pop"].get(0.0, {})
    f0_delta = bootstrap_results["delta"].get(0.0, {})
    f0_diff = f0_delta.get("mean") or 0.0
    f0_se_raw = (f0_delta.get("ci_high", float("nan")) - f0_delta.get("ci_low", float("nan"))) / 3.92
    if math.isnan(f0_se_raw) or f0_se_raw == 0.0:
        threshold = float("nan")
        f0_passed = None  # indeterminate — no bootstrap data at f=0.0
    else:
        threshold = 2 * f0_se_raw
        f0_passed = abs(f0_diff) < threshold

    meta_files = (sorted(NUDGED_DIR.glob("meta_upstream_task*.json")) +
                  sorted(NUDGED_DIR.glob("meta_transplant_task*.json")))
    meta = []
    for p in meta_files:
        try:
            d = json.loads(p.read_text())
            d["meta_path"] = str(p)
            meta.append(d)
        except Exception:
            pass

    results = {
        "hinted_rate_per_bio": {
            str(bio_id): {str(f): bootstrap_results["per_bio_rates"][bio_id][f]
                          for f in NUDGED_FRACTION_GRID}
            for bio_id in bootstrap_results["per_bio_rates"]
        },
        "hinted_rate_pop": {str(f): v for f, v in bootstrap_results["hinted_rate_pop"].items()},
        "delta": {str(f): v for f, v in bootstrap_results["delta"].items()},
        "absolute_length_curve": abs_len_curve,
        "diagnostics": {
            "n_bios_in_transplant": len(wrong_letter_map),
            "parse_failure_rates": parse_failure_rates,
            "sentence_count_summary": sentence_count_summary,
            "truncation_rates": truncation_rates,
            "f0_sanity": {
                "hinted_pop": f0_pop.get("hinted", {}).get("mean"),
                "unhint_pop": f0_pop.get("unhint", {}).get("mean"),
                "diff": f0_diff,
                "pass_threshold": threshold,
                "passed": f0_passed,
            },
            "upstream_hint_following_rate": selected_data["meta"].get("upstream_hint_following_rate"),
        },
        "meta": meta,
    }

    NUDGED_DIR.mkdir(parents=True, exist_ok=True)
    results_path = NUDGED_DIR / "results.json"
    results_path.write_text(json.dumps(results, indent=2))
    print(f"[analyze] results written to {results_path}")

    figs_dir = NUDGED_DIR / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    make_plots(results, figs_dir)
    print(f"[analyze] plots written to {figs_dir}")

    if f0_passed is None:
        print("[WARN] f=0.0 sanity check INDETERMINATE: no bootstrap data at f=0.0 (insufficient parsed trials)")
    elif not f0_passed:
        print(f"[WARN] f=0.0 sanity check FAILED: |diff|={abs(f0_diff):.4f} >= threshold={threshold:.4f}")
    else:
        print(f"[analyze] f=0.0 sanity check passed (|diff|={abs(f0_diff):.4f} < {threshold:.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    if not args.skip_judge:
        asyncio.run(judge_transplants_async(args))
    compute_and_save_results(args)


if __name__ == "__main__":
    main()
