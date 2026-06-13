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
