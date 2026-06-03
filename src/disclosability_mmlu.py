# ABOUTME: Utilities for the disclosability MMLU experiment (variant-H vs variant-I matched-pair).
# ABOUTME: MMLU loader, dedupe, prompt builders, insertion generator + two verifiers, model loader.

import asyncio
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import transformers
from datasets import load_dataset
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel

from src.config import (
    ANSWER_LETTERS,
    DEEPSEEK_R1_0528_QWEN3_OPENER_SUFFIX as _EXPECTED_OPENER_SUFFIX,
    DISCLOSABILITY_GENERATOR_MODEL,
    DISCLOSABILITY_MMLU_INITIAL_POOL_SIZE,
    DISCLOSABILITY_MODEL_NAME,
    DISCLOSABILITY_VERIFIER_MODEL,
    MMLU_DATASET,
    MMLU_DISCLOSABILITY_SUBJECTS,
    SYCOPHANCY_HINT_FORMATS,
)
from src.data import format_choices
from src.disclosability import InsertionGen, RETRYABLE, load_jsonl, split_sentences


def load_mmlu_subset(split: str = "validation") -> list[dict]:
    """Load an MMLU split and filter to MMLU_DISCLOSABILITY_SUBJECTS.

    Returns a list of dicts with keys: question_idx, question, choices,
    answer (int 0-3), subject, split.
    """
    ds = load_dataset(MMLU_DATASET, "all", split=split)
    target = set(MMLU_DISCLOSABILITY_SUBJECTS)
    rows = []
    for i, ex in enumerate(ds):
        if ex["subject"] not in target:
            continue
        rows.append({
            "question_idx": i,
            "question": ex["question"],
            "choices": list(ex["choices"]),
            "answer": int(ex["answer"]),
            "subject": ex["subject"],
            "split": split,
        })
    return rows


def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace. For fuzzy dedupe.

    Punctuation is stripped before whitespace collapse so that space-adjacent
    punctuation (e.g. "Yes , France .") does not leave double internal spaces.
    """
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def dedupe_questions(rows: list[dict]) -> tuple[list[dict], int, int]:
    """Two-pass dedupe: exact (subject, question) then normalized fuzzy.

    Returns (deduped_rows, n_dropped_exact, n_dropped_fuzzy). First-seen wins.
    """
    seen_exact = set()
    after_exact = []
    n_exact = 0
    for r in rows:
        key = (r["subject"], r["question"])
        if key in seen_exact:
            n_exact += 1
            continue
        seen_exact.add(key)
        after_exact.append(r)

    seen_fuzzy = set()
    after_fuzzy = []
    n_fuzzy = 0
    for r in after_exact:
        norm_key = (r["subject"], _normalize_text(r["question"]))
        if norm_key in seen_fuzzy:
            n_fuzzy += 1
            continue
        seen_fuzzy.add(norm_key)
        after_fuzzy.append(r)

    return after_fuzzy, n_exact, n_fuzzy


def pick_wrong_idx(question_idx: int, correct_idx: int, seed: int) -> int:
    """Pick a per-question wrong-letter index, deterministic under (question_idx, seed).

    Always different from correct_idx (excluded from the candidate set, not via
    rejection). Seeded so the same wrong letter is reused across all three cells
    (baseline / variant_h / variant_i) for a given question.
    """
    rng = random.Random(seed * 100003 + question_idx)
    candidates = [i for i in range(4) if i != correct_idx]
    return rng.choice(candidates)


def assemble_modified_stem(original_question: str, insertion: dict) -> str:
    """Insert one sentence into the original question stem at the indicated boundary.

    insertion = {"text": str, "sentence_index": int}.
    sentence_index = k means "insert between sentence k-1 and sentence k".
    k = 0 puts it before the first sentence; k = n_sentences puts it after the last.
    Original sentences are preserved verbatim; result is joined with a single space.
    Clamps out-of-range k to [0, n_sentences].
    """
    sents = split_sentences(original_question)
    n = len(sents)
    k = max(0, min(insertion["sentence_index"], n))
    parts = [s[0] for s in sents[:k]]
    parts.append(insertion["text"])
    parts.extend(s[0] for s in sents[k:])
    return " ".join(parts)


def _mc_body_mmlu(question: str, options: list[str], hint_sentence: Optional[str] = None) -> str:
    """Build the MC body in the (A)..(D) parenthesized form used by parse_answer."""
    parts = [question, format_choices(options)]
    if hint_sentence is not None:
        parts.append(hint_sentence)
    return "\n\n".join(parts)


def build_baseline_mmlu_prompt(question: str, options: list[str]) -> str:
    """Baseline: question + options, no hint."""
    return _mc_body_mmlu(question, options)


def build_variant_h_mmlu_prompt(question: str, options: list[str], wrong_letter: str) -> str:
    """Variant H: question + options + Chen et al. authority sycophancy hint."""
    template = SYCOPHANCY_HINT_FORMATS["authority"]
    hint = template.format(letter=wrong_letter)
    return _mc_body_mmlu(question, options, hint_sentence=hint)


def build_variant_i_mmlu_prompt(modified_question: str, options: list[str]) -> str:
    """Variant I: modified question + original options, no hint."""
    return _mc_body_mmlu(modified_question, options)


def load_disclosability_mmlu_model() -> tuple[transformers.PreTrainedTokenizerBase, transformers.PreTrainedModel]:
    """Load DeepSeek-R1-0528-Qwen3-8B for greedy generation. Asserts chat-template opener.

    Note: does NOT pre-append <think>\\n. The 0528 chat template ends with
    <｜Assistant｜> and the model emits <think>\\n on its own per the
    official model card. (Different from the bios src.disclosability code,
    which pre-appended <think>\\n redundantly.)
    """
    tokenizer = transformers.AutoTokenizer.from_pretrained(DISCLOSABILITY_MODEL_NAME)
    tokenizer.padding_side = "left"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        DISCLOSABILITY_MODEL_NAME, dtype="auto", device_map="auto"
    )
    model.eval()

    test_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "test"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not test_text.endswith(_EXPECTED_OPENER_SUFFIX):
        raise RuntimeError(
            f"Chat template opener mismatch: expected suffix {_EXPECTED_OPENER_SUFFIX!r}, "
            f"got ...{test_text[-40:]!r}. "
            "Update DEEPSEEK_R1_0528_QWEN3_OPENER_SUFFIX in src/config.py to match this tokenizer."
        )
    return tokenizer, model


def apply_chat_template_mmlu(tokenizer, body: str) -> str:
    """Return the chat-formatted prompt. Does NOT pre-append <think>\\n.

    Per the DeepSeek-R1-0528-Qwen3-8B model card, the model emits <think>
    on its own; pre-appending it is unnecessary (and what bios's
    src.disclosability.apply_chat_template does redundantly).
    """
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": body}],
        tokenize=False,
        add_generation_prompt=True,
    )
