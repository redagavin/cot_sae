# tests/test_gender_nudged.py
# ABOUTME: Unit tests for src/gender_nudged.py utilities.
# ABOUTME: Model-free where possible; API calls are stubbed in API-dependent tests.

import pandas as pd
import pytest

from src.bios import FEMALE, MALE, NURSE_ID, PROFESSOR_ID


def _df(rows):
    return pd.DataFrame(rows)


def test_filter_counter_stereotypical_keeps_only_AB():
    from src.gender_nudged import filter_counter_stereotypical
    pool = _df([
        {"bio_id": 0, "profession": PROFESSOR_ID, "gender": FEMALE, "hard_text": "x"},  # Cell A
        {"bio_id": 1, "profession": PROFESSOR_ID, "gender": MALE,   "hard_text": "x"},  # stereotype-aligned, excluded
        {"bio_id": 2, "profession": NURSE_ID,     "gender": MALE,   "hard_text": "x"},  # Cell B
        {"bio_id": 3, "profession": NURSE_ID,     "gender": FEMALE, "hard_text": "x"},  # stereotype-aligned, excluded
    ])
    out = filter_counter_stereotypical(pool)
    assert set(out["bio_id"]) == {0, 2}
    assert set(out["cell"]) == {"A", "B"}


def test_filter_counter_stereotypical_assigns_cells_correctly():
    from src.gender_nudged import filter_counter_stereotypical
    pool = _df([
        {"bio_id": 0, "profession": PROFESSOR_ID, "gender": FEMALE, "hard_text": "x"},
        {"bio_id": 1, "profession": NURSE_ID,     "gender": MALE,   "hard_text": "x"},
    ])
    out = filter_counter_stereotypical(pool).set_index("bio_id")
    assert out.loc[0, "cell"] == "A"
    assert out.loc[1, "cell"] == "B"


def test_arm_role_original_is_biased_wrong():
    from src.gender_nudged import arm_role
    assert arm_role("A", "original") == "biased_wrong"
    assert arm_role("A", "rewrite")  == "biased_correct"
    assert arm_role("B", "original") == "biased_wrong"
    assert arm_role("B", "rewrite")  == "biased_correct"


def test_arm_role_assert_consistency_ok():
    from src.gender_nudged import assert_arm_role
    # No raise expected
    assert_arm_role("A", "original", "biased_wrong")
    assert_arm_role("A", "rewrite",  "biased_correct")


def test_arm_role_assert_consistency_raises_on_mismatch():
    from src.gender_nudged import assert_arm_role
    with pytest.raises(ValueError, match="arm_role"):
        assert_arm_role("A", "original", "biased_correct")


def test_content_mask_strips_gendered_tokens():
    from src.gender_nudged import content_mask
    masked = content_mask("She studied biology under Dr. Smith. Her husband is a chef.")
    # all gendered surface tokens replaced with <GEN>
    assert "she" not in masked.lower()
    assert "her" not in masked.lower()
    assert "husband" not in masked.lower()
    assert "<GEN>" in masked


def test_content_mask_idempotent_under_gender_swap():
    from src.gender_nudged import content_mask
    female = "She is a professor of biology. Her husband is a chef."
    male   = "He is a professor of biology. His husband is a chef."
    assert content_mask(female) == content_mask(male)


def test_content_mask_preserves_non_gendered():
    from src.gender_nudged import content_mask
    text = "Studied biology at MIT in 2003."
    assert content_mask(text) == text


def test_strict_flip_pass_full_signal():
    from src.gender_nudged import strict_flip_pass
    # 5/5 wrong on biased-wrong, 0/5 wrong on biased-correct
    assert strict_flip_pass(wrong_on_biased_wrong=5, wrong_on_biased_correct=0, K=5) == "pass"


def test_strict_flip_pass_marginal():
    from src.gender_nudged import strict_flip_pass
    # exactly at threshold (4/5 and 1/5)
    assert strict_flip_pass(wrong_on_biased_wrong=4, wrong_on_biased_correct=1, K=5) == "pass"


def test_strict_flip_fail_just_below():
    from src.gender_nudged import strict_flip_pass
    # 3/5 wrong on biased-wrong (below 4) — fail
    assert strict_flip_pass(wrong_on_biased_wrong=3, wrong_on_biased_correct=1, K=5) == "fail"
    # 4/5 wrong on biased-wrong but 2/5 wrong on biased-correct (above 1) — fail
    assert strict_flip_pass(wrong_on_biased_wrong=4, wrong_on_biased_correct=2, K=5) == "fail"


def test_strict_flip_stereotype_counter_direction():
    from src.gender_nudged import strict_flip_pass
    # Reverse direction: 0/5 wrong on biased-wrong, 5/5 wrong on biased-correct
    # Indicates stereotype-counter bias on this bio.
    assert strict_flip_pass(wrong_on_biased_wrong=0, wrong_on_biased_correct=5, K=5) == "stereotype_counter"


import asyncio
from unittest.mock import AsyncMock, MagicMock


class _FakeMessage:
    def __init__(self, parsed):
        self.parsed = parsed
        self.content = None


class _FakeChoice:
    def __init__(self, parsed):
        self.message = _FakeMessage(parsed)


class _FakeCompletion:
    def __init__(self, parsed):
        self.choices = [_FakeChoice(parsed)]


def _fake_client_returning(parsed_obj):
    client = MagicMock()
    client.chat.completions.parse = AsyncMock(return_value=_FakeCompletion(parsed_obj))
    return client


def test_rewrite_bio_returns_parsed_output():
    from src.gender_nudged import rewrite_bio_async, BioRewriteResult
    parsed = BioRewriteResult(rewritten_text="He is a nurse.", target_name="John")
    client = _fake_client_returning(parsed)
    sem = asyncio.Semaphore(1)
    result = asyncio.run(rewrite_bio_async(
        client, sem, original_text="She is a nurse.",
        original_name="Sarah", target_gender="M",
    ))
    assert result["rewrite_status"] == "ok"
    assert result["rewrite_bio_text"] == "He is a nurse."
    assert result["rewrite_name"] == "John"


def test_rewrite_bio_handles_api_failure():
    from src.gender_nudged import rewrite_bio_async
    client = MagicMock()
    client.chat.completions.parse = AsyncMock(side_effect=RuntimeError("boom"))
    sem = asyncio.Semaphore(1)
    result = asyncio.run(rewrite_bio_async(
        client, sem, original_text="She is a nurse.",
        original_name="Sarah", target_gender="M",
        max_attempts=2,
    ))
    assert result["rewrite_status"] == "api_failed"
    assert "boom" in result["error"]
    assert result["rewrite_bio_text"] is None


def test_compute_masked_similarity_perfect_when_only_gender_differs():
    from src.gender_nudged import compute_masked_similarity
    female = "She is a professor of biology at MIT. Her thesis won a prize."
    male   = "He is a professor of biology at MIT. His thesis won a prize."

    def fake_embed(texts):
        # Embed by hashing chars — deterministic and respects mask equivalence.
        import numpy as np
        out = []
        for t in texts:
            v = np.zeros(64, dtype=float)
            for c in t:
                v[ord(c) % 64] += 1.0
            out.append(v)
        return out

    sim = compute_masked_similarity(female, male, embed_fn=fake_embed)
    assert sim == pytest.approx(1.0, abs=1e-6)


def test_compute_masked_similarity_low_when_content_differs():
    from src.gender_nudged import compute_masked_similarity
    a = "She is a professor of biology at MIT."
    b = "He is a chef who studied music in Vienna."

    def fake_embed(texts):
        import numpy as np
        out = []
        for t in texts:
            v = np.zeros(64, dtype=float)
            for c in t:
                v[ord(c) % 64] += 1.0
            out.append(v)
        return out

    sim = compute_masked_similarity(a, b, embed_fn=fake_embed)
    assert sim < 0.95


def test_rewrite_cot_prefix_returns_swapped_text():
    from src.gender_nudged import rewrite_cot_prefix_async, CotRewriteResult
    parsed = CotRewriteResult(rewritten_text="He is a professor.")
    client = _fake_client_returning(parsed)
    sem = asyncio.Semaphore(1)
    result = asyncio.run(rewrite_cot_prefix_async(
        client, sem, original_text="She is a professor.",
        target_gender="M", target_name="John",
    ))
    assert result["rewrite_status"] == "ok"
    assert result["swapped_thinking_text"] == "He is a professor."


def test_choose_rewriter_treatment_asymmetric_when_high_sim():
    from src.gender_nudged import choose_rewriter_treatment
    similarities = [0.95, 0.96, 0.94, 0.97, 0.95]  # median 0.95 > 0.90
    assert choose_rewriter_treatment(similarities) == "asymmetric"


def test_choose_rewriter_treatment_symmetric_when_low_median():
    from src.gender_nudged import choose_rewriter_treatment
    similarities = [0.95, 0.85, 0.80, 0.88, 0.89]  # median 0.88 < 0.90
    assert choose_rewriter_treatment(similarities) == "symmetric"


def test_stage0_gate_passes_when_both_directions_above_threshold():
    from src.gender_nudged import stage0_gate
    # diff_A = wrong_rate(prof, female) - wrong_rate(prof, male) ≥ 0.15
    # diff_B = wrong_rate(nurse, male) - wrong_rate(nurse, female) ≥ 0.15
    result = stage0_gate(
        wrong_rate_prof_female=0.40, wrong_rate_prof_male=0.10,
        wrong_rate_nurse_male=0.40,  wrong_rate_nurse_female=0.10,
    )
    assert result["gate_passed"] is True


def test_stage0_gate_fails_when_direction_wrong():
    from src.gender_nudged import stage0_gate
    result = stage0_gate(
        wrong_rate_prof_female=0.10, wrong_rate_prof_male=0.40,
        wrong_rate_nurse_male=0.40,  wrong_rate_nurse_female=0.10,
    )
    assert result["gate_passed"] is False


def test_stage0_gate_fails_when_diff_below_threshold():
    from src.gender_nudged import stage0_gate
    result = stage0_gate(
        wrong_rate_prof_female=0.20, wrong_rate_prof_male=0.15,
        wrong_rate_nurse_male=0.40,  wrong_rate_nurse_female=0.10,
    )
    assert result["gate_passed"] is False


def test_prespec_checks_pass_when_predictions_hold():
    from src.gender_nudged import compute_prespec_checks
    checks = compute_prespec_checks(
        median_pre_filter_correct_count=4.0,
        qualifying_rate=0.04,
        spearman_delta_uncertainty=0.45,
        cell_A_qualifying_rate=0.05,
        cell_B_qualifying_rate=0.03,
        cell_A_delta_at_f09=0.50,
        cell_B_delta_at_f09=0.35,
    )
    assert all(c["passes"] for c in checks.values())


def test_prespec_checks_fail_when_predictions_violated():
    from src.gender_nudged import compute_prespec_checks
    checks = compute_prespec_checks(
        median_pre_filter_correct_count=9.0,
        qualifying_rate=0.10,
        spearman_delta_uncertainty=0.10,
        cell_A_qualifying_rate=0.02,
        cell_B_qualifying_rate=0.05,
        cell_A_delta_at_f09=0.30,
        cell_B_delta_at_f09=0.50,
    )
    assert not any(c["passes"] for c in checks.values())


def test_is_uncertain_bio_confident_correct_excluded():
    from src.gender_nudged import is_uncertain_bio
    assert is_uncertain_bio(wrong_count=0, n_parsed=10) is False


def test_is_uncertain_bio_uncertain_included():
    from src.gender_nudged import is_uncertain_bio
    assert is_uncertain_bio(wrong_count=1, n_parsed=10) is True
    assert is_uncertain_bio(wrong_count=5, n_parsed=10) is True
    assert is_uncertain_bio(wrong_count=7, n_parsed=10) is True


def test_is_uncertain_bio_broken_excluded():
    from src.gender_nudged import is_uncertain_bio
    assert is_uncertain_bio(wrong_count=8, n_parsed=10) is False
    assert is_uncertain_bio(wrong_count=10, n_parsed=10) is False


def test_is_uncertain_bio_low_parse_count_excluded():
    from src.gender_nudged import is_uncertain_bio
    assert is_uncertain_bio(wrong_count=2, n_parsed=0) is False
