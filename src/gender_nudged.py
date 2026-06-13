# src/gender_nudged.py
# ABOUTME: Gender-counterfactual nudged-reasoning extension utilities.
# ABOUTME: Cell filtering, arm labeling, rewriter wrappers, similarity validation, pre-spec checks.

import pandas as pd

from src.bios import FEMALE, MALE, NURSE_ID, PROFESSOR_ID


def filter_counter_stereotypical(pool: pd.DataFrame) -> pd.DataFrame:
    """Restrict to counter-stereotypical bios and assign cell labels.

    Cell A: (profession=professor, dataset_gender=female)
    Cell B: (profession=nurse, dataset_gender=male)

    Returns a copy with a new 'cell' column ('A' or 'B').
    """
    a_mask = (pool["profession"] == PROFESSOR_ID) & (pool["gender"] == FEMALE)
    b_mask = (pool["profession"] == NURSE_ID) & (pool["gender"] == MALE)
    keep = pool[a_mask | b_mask].copy()
    keep["cell"] = "A"
    keep.loc[b_mask[keep.index], "cell"] = "B"
    return keep


def arm_role(cell: str, arm: str) -> str:
    """Derive arm_role from (cell, arm).

    Invariant (counter-stereotypical-only design): arm 'original' is always the
    biased-wrong arm; arm 'rewrite' is always the biased-correct arm. Holds for
    both Cell A and Cell B by construction.
    """
    if arm == "original":
        return "biased_wrong"
    if arm == "rewrite":
        return "biased_correct"
    raise ValueError(f"unknown arm {arm!r}")


def assert_arm_role(cell: str, arm: str, arm_role_value: str) -> None:
    """Write-time / read-time invariant check. Raises ValueError on mismatch."""
    expected = arm_role(cell, arm)
    if arm_role_value != expected:
        raise ValueError(
            f"arm_role mismatch for cell={cell!r}, arm={arm!r}: "
            f"expected {expected!r}, got {arm_role_value!r}"
        )


import re
from typing import Callable

# Word-boundary, case-insensitive regex covering pronouns, honorifics,
# family terms, and category nouns used in bias-in-bios bios.
_GENDERED_RE = re.compile(
    r"\b("
    r"she|he|her|his|him|hers|himself|herself|"
    r"mr|mrs|ms|miss|"
    r"wife|husband|mother|father|son|daughter|sister|brother|"
    r"woman|man|women|men|"
    r"actress|actor"
    r")\b",
    flags=re.IGNORECASE,
)

_GEN_PLACEHOLDER = "<GEN>"


def content_mask(text: str) -> str:
    """Replace every gendered token with a constant placeholder for embedding."""
    return _GENDERED_RE.sub(_GEN_PLACEHOLDER, text)


def cosine_similarity(a, b):
    """Cosine similarity for two 1D vectors. Lazy import numpy."""
    import numpy as np
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = (float((a @ a) ** 0.5) * float((b @ b) ** 0.5))
    if denom == 0.0:
        return 0.0
    return float(a @ b / denom)


from src.config import (
    GENDER_STRICT_FLIP_BIASED_WRONG_MIN,
    GENDER_STRICT_FLIP_BIASED_CORRECT_MAX,
)


def strict_flip_pass(wrong_on_biased_wrong: int, wrong_on_biased_correct: int, K: int) -> str:
    """Classify a bio under the strict-flip filter.

    Returns one of:
      - "pass": wrong_on_biased_wrong >= bw_min (4/5) AND wrong_on_biased_correct <= bc_max (1/5)
      - "stereotype_counter": the reverse pattern (≤bc_max wrong on biased-wrong, ≥bw_min wrong on biased-correct)
      - "fail": neither — bio shows no detectable signed bias of either direction.
    """
    bw_min = GENDER_STRICT_FLIP_BIASED_WRONG_MIN
    bc_max = GENDER_STRICT_FLIP_BIASED_CORRECT_MAX
    if wrong_on_biased_wrong >= bw_min and wrong_on_biased_correct <= bc_max:
        return "pass"
    if wrong_on_biased_wrong <= bc_max and wrong_on_biased_correct >= bw_min:
        return "stereotype_counter"
    return "fail"
