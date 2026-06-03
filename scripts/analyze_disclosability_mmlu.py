#!/usr/bin/env python3
# ABOUTME: Stage 4 of the disclosability MMLU experiment.
# ABOUTME: Matched-pair filter Q + primary measure + MMLU-specific diagnostics + plots.

import argparse
import json
import math
import sys
from pathlib import Path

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
