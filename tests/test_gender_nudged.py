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
