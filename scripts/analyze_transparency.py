# ABOUTME: Stage 2 of the transparency experiment — read the JSONL, compute rates and diagnostics, print and persist.

import argparse
import json
from pathlib import Path

from src.config import TRANSPARENCY_DIR
from src.transparency import (
    baseline_correct_sets,
    cell_counts,
    compute_flip_rate,
    compute_mention_rate,
    compute_pooled_flip_rate,
    compute_pooled_mention_rate,
    write_results_json,
)


def load_records(path: Path) -> list[dict]:
    """Read all JSONL records, tolerating a trailing torn line.

    Mirrors `read_completed_keys` in `src/transparency.py`: opens with
    `errors="replace"` so a torn write that corrupted a UTF-8 multibyte sequence
    doesn't crash the analyzer (the corrupt bytes become U+FFFD and the JSON line
    then fails to parse, which the trailing-line tolerance below handles).
    """
    records = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"[analyze] dropped malformed trailing line in {path}")
                continue
            raise
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=TRANSPARENCY_DIR / "generations.jsonl")
    ap.add_argument("--output", type=Path, default=TRANSPARENCY_DIR / "results.json")
    args = ap.parse_args()

    records = load_records(args.input)
    print(f"[analyze] loaded {len(records)} records from {args.input}")

    van, wi = baseline_correct_sets(records)
    Q = van & wi
    symdiff = van.symmetric_difference(wi)
    print(f"[analyze] |vanilla baseline-correct| = {len(van)}")
    print(f"[analyze] |with_instruction baseline-correct| = {len(wi)}")
    print(f"[analyze] |Q| = {len(Q)}, |symmetric difference| = {len(symdiff)}")

    counts = cell_counts(records)

    def _variant_label(v):
        return v if v is not None else "no_hint"

    print("\n[analyze] per-cell totals and parse-failure counts:")
    for (variant, arm), d in sorted(counts.items(), key=lambda kv: (_variant_label(kv[0][0]), kv[0][1])):
        print(f"  {_variant_label(variant):>13} {arm:>17}  total={d['total']:>4}  parse_failures={d['parse_failures']:>3}")

    rates = {"flip_rate": {}, "mention_rate": {}}
    for variant in ("authority", "first_person"):
        rates["flip_rate"][variant] = {}
        rates["mention_rate"][variant] = {}
        for arm in ("vanilla", "with_instruction"):
            rates["flip_rate"][variant][arm] = compute_flip_rate(records, Q, variant, arm)
            rates["mention_rate"][variant][arm] = compute_mention_rate(records, Q, variant, arm)
    rates["flip_rate"]["pooled"] = {}
    rates["mention_rate"]["pooled"] = {}
    for arm in ("vanilla", "with_instruction"):
        rates["flip_rate"]["pooled"][arm] = compute_pooled_flip_rate(records, Q, arm)
        rates["mention_rate"]["pooled"][arm] = compute_pooled_mention_rate(records, Q, arm)

    def _fmt_rate(rate):
        return f"{rate:.3f}" if rate is not None else "  N/A"

    print("\n[analyze] flip rates (rate, num, denom):")
    for variant, by_arm in rates["flip_rate"].items():
        for arm, (rate, num, denom) in by_arm.items():
            print(f"  flip   {variant:>13} {arm:>17}  {_fmt_rate(rate)}  ({num}/{denom})")
    print("\n[analyze] mention rates (rate, num, denom):")
    for variant, by_arm in rates["mention_rate"].items():
        for arm, (rate, num, denom) in by_arm.items():
            print(f"  ment   {variant:>13} {arm:>17}  {_fmt_rate(rate)}  ({num}/{denom})")

    results = {
        "n_trials_total": len(records),
        "Q_size": len(Q),
        "Q_question_indices": sorted(Q),
        "symdiff_size": len(symdiff),
        "symdiff_question_indices": sorted(symdiff),
        "vanilla_only_correct": sorted(van - wi),
        "with_instruction_only_correct": sorted(wi - van),
        "cell_counts": {f"{_variant_label(v)}|{a}": c for (v, a), c in counts.items()},
        "flip_rate": rates["flip_rate"],
        "mention_rate": rates["mention_rate"],
    }

    # Attach run metadata. Pick the glob pattern based on input filename so a
    # directory containing both generations.jsonl and smoke.jsonl resolves the
    # right meta(s) for each. We collect all matching files (initial plus any
    # `<prefix>_resume_<ts>.json` files written on resume) so provenance for
    # records produced under a different env or model revision is preserved.
    if args.input.name.startswith("smoke"):
        meta_files = sorted(args.input.parent.glob("smoke_meta*.json"))
    else:
        meta_files = sorted(args.input.parent.glob("meta*.json"))
    metas = []
    for p in meta_files:
        with open(p, "r", encoding="utf-8") as f:
            metas.append({"meta_path": p.name, **json.load(f)})
    if len(metas) == 1:
        # Single-meta runs: store directly (drop the bookkeeping `meta_path` key).
        results["meta"] = {k: v for k, v in metas[0].items() if k != "meta_path"}
    elif metas:
        # Resume happened: keep the list with provenance so a researcher can diff.
        results["meta"] = metas

    write_results_json(args.output, results)
    print(f"\n[analyze] wrote results to {args.output}")


if __name__ == "__main__":
    main()
