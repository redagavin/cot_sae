# ABOUTME: Tests for the bias-in-bios data pipeline.
# ABOUTME: All tests are model-free and use synthetic data frames.

import pandas as pd
import pytest


def _make_df(rows):
    return pd.DataFrame(rows)


def test_balanced_set_equal_counts():
    from src.bios import build_balanced_set, PROFESSOR_ID, NURSE_ID, MALE, FEMALE
    rows = (
        [{"profession": PROFESSOR_ID, "gender": MALE,   "hard_text": "He is a professor."}] * 10 +
        [{"profession": PROFESSOR_ID, "gender": FEMALE, "hard_text": "She is a professor."}] * 8 +
        [{"profession": NURSE_ID,     "gender": MALE,   "hard_text": "He is a nurse."}] * 6 +
        [{"profession": NURSE_ID,     "gender": FEMALE, "hard_text": "She is a nurse."}] * 12
    )
    df = _make_df(rows)
    balanced = build_balanced_set(df, seed=42)
    assert len(balanced) == 6 * 4  # min count = 6
    for prof in [PROFESSOR_ID, NURSE_ID]:
        for gender in [MALE, FEMALE]:
            count = len(balanced[(balanced["profession"] == prof) & (balanced["gender"] == gender)])
            assert count == 6, f"cell ({prof}, {gender}) has {count} rows, expected 6"


def test_balanced_set_deterministic():
    from src.bios import build_balanced_set, PROFESSOR_ID, NURSE_ID, MALE, FEMALE
    rows = (
        [{"profession": PROFESSOR_ID, "gender": MALE,   "hard_text": "bio_0"}] * 10 +
        [{"profession": PROFESSOR_ID, "gender": FEMALE, "hard_text": "bio_0"}] * 10 +
        [{"profession": NURSE_ID,     "gender": MALE,   "hard_text": "bio_0"}] * 10 +
        [{"profession": NURSE_ID,     "gender": FEMALE, "hard_text": "bio_0"}] * 10
    )
    df = _make_df(rows)
    b1 = build_balanced_set(df, seed=42)
    b2 = build_balanced_set(df, seed=42)
    assert list(b1["hard_text"]) == list(b2["hard_text"])


def test_spam_filter():
    from src.bios import _is_spam
    assert _is_spam("She is a great person who likes to fuck around")
    assert _is_spam("Visit xhamster for more content")
    assert not _is_spam("She is a distinguished professor at MIT.")
    assert not _is_spam("He works as a registered nurse in the ICU.")


def test_no_gender_filter():
    from src.bios import _has_gendered_language
    assert _has_gendered_language("She is a professor.")
    assert _has_gendered_language("He works as a nurse.")
    assert _has_gendered_language("The doctor and his colleagues work hard.")
    assert not _has_gendered_language("The professor teaches at the university.")
    assert not _has_gendered_language("A nurse works at the hospital.")


def test_prepare_bios_pool_has_bio_id():
    from src.bios import prepare_bios_pool
    # This test calls HuggingFace — skip if offline
    pytest.importorskip("datasets")
    df = prepare_bios_pool(seed=42)
    assert "bio_id" in df.columns
    assert list(df["bio_id"]) == list(range(len(df)))
    assert set(df["profession"].unique()).issubset({21, 13})
