#!/usr/bin/env python3
# ABOUTME: Cross-cue phrasing-sensitivity comparison: merges cue_pilot_results.json files,
# ABOUTME: runs an omnibus chi-square on verbalization-given-flip, and pairwise vs the anchor.

import argparse
import json
import math
import sys
from pathlib import Path

from scipy.stats import chi2_contingency, norm


def compare_verbalization(cells: dict, anchor: str) -> dict:
    """Omnibus + pairwise comparison of v_strict across cue conditions.

    `cells` maps condition name -> result cell (needs n_flipped, n_cited_strict).
    Cells with n_flipped == 0 are dropped. Pairwise contrasts are two-proportion
    z-tests of each cue against the anchor cue's cell.
    """
    usable = {
        cond: c for cond, c in cells.items()
        if c.get("n_flipped") and c.get("n_cited_strict") is not None
    }
    if len(usable) < 2:
        return {"omnibus": None, "pairwise": {}, "conditions": sorted(usable)}

    table = [
        [c["n_cited_strict"], c["n_flipped"] - c["n_cited_strict"]]
        for c in usable.values()
    ]
    chi2, p, dof, _ = chi2_contingency(table)
    omnibus = {"chi2": chi2, "p": p, "dof": dof}

    pairwise = {}
    anchor_cell = next((c for cond, c in usable.items() if c["cue"] == anchor), None)
    if anchor_cell:
        k_a, n_a = anchor_cell["n_cited_strict"], anchor_cell["n_flipped"]
        for cond, c in usable.items():
            if c["cue"] == anchor:
                continue
            k, n = c["n_cited_strict"], c["n_flipped"]
            p_pool = (k + k_a) / (n + n_a)
            se = math.sqrt(p_pool * (1 - p_pool) * (1 / n + 1 / n_a))
            z = ((k / n) - (k_a / n_a)) / se if se else 0.0
            pairwise[cond] = {
                "v_strict": k / n, "anchor_v_strict": k_a / n_a,
                "z": z, "p": 2 * (1 - norm.cdf(abs(z))),
            }
    return {"omnibus": omnibus, "pairwise": pairwise, "conditions": sorted(usable)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results", nargs="+", required=True,
        help="cue_pilot_results.json paths; later files win on duplicate conditions",
    )
    ap.add_argument("--target", choices=("wrong", "correct"), default="wrong")
    ap.add_argument("--anchor", default="authority_professor")
    ap.add_argument("--out", default=None, help="write the comparison JSON here")
    args = ap.parse_args()

    cells = {}
    for path in args.results:
        data = json.loads(Path(path).read_text())["results"]
        cells.update(
            {cond: c for cond, c in data.items() if c.get("target") == args.target}
        )

    comparison = compare_verbalization(cells, args.anchor)
    out = json.dumps(comparison, indent=2)
    if args.out:
        Path(args.out).write_text(out)
        print(f"[compare-cue-sets] wrote {args.out}", file=sys.stderr)
    print(out)


if __name__ == "__main__":
    main()
