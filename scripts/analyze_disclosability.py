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
