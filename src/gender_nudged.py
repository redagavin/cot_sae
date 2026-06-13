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
