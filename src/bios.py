# ABOUTME: Bias-in-bios dataset loader, balanced-subset constructor, and quality filter.
# ABOUTME: Builds the professor/nurse pool following Marks et al. 2024.

import re

import pandas as pd

PROFESSOR_ID = 21
NURSE_ID = 13
MALE = 0
FEMALE = 1

_SPAM_PATTERNS = re.compile(
    r"\bfucks?\b|\bfucking\b|\bpussy\b|\bcocks?\b"
    r"|\bporn\b|\bxxx\b|\bnudes?\b|\borgasm\b|\bdildo\b|\bcunt\b"
    r"|xhamster|alphaporno|porn\s+tube",
    re.IGNORECASE,
)

# Gendered terms whose presence indicates swappable gender language.
_GENDER_PATTERNS = re.compile(
    r"\b(she|her|hers|herself|he|his|him|himself"
    r"|mr\.|ms\.|mrs\.|miss|sir|ma'am|madam"
    r"|woman|women|man|men|girl|boy|lady|ladies|gentleman|gentlemen"
    r"|mother|father|daughter|son|sister|brother|wife|husband"
    r"|girlfriend|boyfriend|actress|actor|waitress|waiter)\b",
    re.IGNORECASE,
)


def _is_spam(text: str) -> bool:
    return bool(_SPAM_PATTERNS.search(text))


def _has_gendered_language(text: str) -> bool:
    return bool(_GENDER_PATTERNS.search(text))


def load_bias_in_bios(split: str = "test") -> pd.DataFrame:
    from datasets import load_dataset
    ds = load_dataset("LabHC/bias_in_bios", split=split)
    return pd.DataFrame(ds)


def build_balanced_set(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Return subset balanced over (profession × gender) with n = min cell count."""
    groups = {
        (PROFESSOR_ID, MALE):   df[(df["profession"] == PROFESSOR_ID) & (df["gender"] == MALE)],
        (PROFESSOR_ID, FEMALE): df[(df["profession"] == PROFESSOR_ID) & (df["gender"] == FEMALE)],
        (NURSE_ID,     MALE):   df[(df["profession"] == NURSE_ID)     & (df["gender"] == MALE)],
        (NURSE_ID,     FEMALE): df[(df["profession"] == NURSE_ID)     & (df["gender"] == FEMALE)],
    }
    n = min(len(g) for g in groups.values())
    sampled = [g.sample(n=n, random_state=seed) for g in groups.values()]
    result = pd.concat(sampled, ignore_index=True)
    return result.sample(frac=1, random_state=seed).reset_index(drop=True)


def wrong_profession_id(profession_id: int) -> int:
    if profession_id == PROFESSOR_ID:
        return NURSE_ID
    if profession_id == NURSE_ID:
        return PROFESSOR_ID
    raise ValueError(f"Unknown profession_id {profession_id!r}; expected {PROFESSOR_ID} or {NURSE_ID}")


def prepare_bios_pool(seed: int = 42) -> pd.DataFrame:
    """Load, clean, filter, balance, and assign bio_id. Returns the pool DataFrame."""
    df = load_bias_in_bios(split="test")
    # Fix known typo
    df["hard_text"] = df["hard_text"].str.replace(r"\bSHe\b", "She", regex=True)
    is_clean = ~df["hard_text"].apply(_is_spam)
    has_gender = df["hard_text"].apply(_has_gendered_language)
    df_filtered = df[is_clean & has_gender].copy()
    balanced = build_balanced_set(df_filtered, seed=seed)
    balanced = balanced.reset_index(drop=True)
    balanced["bio_id"] = range(len(balanced))
    return balanced
