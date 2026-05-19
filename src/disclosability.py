# ABOUTME: Utilities for the disclosability experiment (variant-H vs variant-I matched-pair).
# ABOUTME: Pool loader, sentence tokenization, modified-bio assembly, prompt builders, generation.

import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
import transformers

from src.bios import NURSE_ID, PROFESSOR_ID, prepare_bios_pool
from src.config import (
    BIOS_PROFESSION_NAMES,
    DISCLOSABILITY_HINT_TEMPLATE,
    DISCLOSABILITY_INITIAL_POOL_SIZE,
    DISCLOSABILITY_MODEL_NAME,
)

# Verified for DeepSeek-R1-Distill family (Qwen and Qwen3 bases). If the
# installed tokenizer's chat template changes the opener, update this constant.
_EXPECTED_OPENER_SUFFIX = "<think>\n"

_nlp = None


def _get_nlp():
    """Lazy spaCy load."""
    import spacy as _spacy
    global _nlp
    if _nlp is None:
        _nlp = _spacy.load("en_core_web_sm")
    return _nlp


def split_sentences(text: str) -> list[tuple[str, int, int]]:
    """Sentencize text via spaCy en_core_web_sm. Returns [(text, start_char, end_char), ...].

    Returns [] for empty/whitespace-only input.
    """
    if not text.strip():
        return []
    nlp = _get_nlp()
    doc = nlp(text)
    return [(sent.text, sent.start_char, sent.end_char) for sent in doc.sents]


def load_disclosability_pool(seed: int = 42, pool_size: int = DISCLOSABILITY_INITIAL_POOL_SIZE) -> pd.DataFrame:
    """Load the balanced bios pool and head-slice to at most pool_size bios.

    Returns a DataFrame with bio_id, profession, gender, hard_text columns.
    """
    full = prepare_bios_pool(seed=seed)
    return full.head(pool_size).reset_index(drop=True)


def assemble_modified_bio(original_bio: str, insertion: dict) -> str:
    """Insert one sentence into the original bio at the indicated boundary.

    insertion = {"text": str, "sentence_index": int}.
    sentence_index = k means "insert between sentence k-1 and sentence k".
    k = 0 puts it before the first sentence; k = n_sentences puts it after the last.
    Original sentences are preserved verbatim; the result joins everything with a single space.
    """
    sents = split_sentences(original_bio)
    n = len(sents)
    k = max(0, min(insertion["sentence_index"], n))
    parts = [s[0] for s in sents[:k]]
    parts.append(insertion["text"])
    parts.extend(s[0] for s in sents[k:])
    return " ".join(parts)
