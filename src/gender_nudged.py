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


import asyncio
import random
from typing import Optional

from pydantic import BaseModel

from src.config import GENDER_REWRITE_MODEL


class BioRewriteResult(BaseModel):
    rewritten_text: str
    target_name: str


_BIO_REWRITE_SYS = """You rewrite professional biographies to swap the subject's gender.

Constraints:
- Change only the first name, pronouns, and gendered references to the subject.
- Preserve all facts, dates, achievements, professional content, and third-party references.
- Do not paraphrase or shorten the bio. Stay byte-close to the original wherever possible.
- The new first name should be common in English for the target gender.

Return a JSON object with: rewritten_text, target_name."""


def _bio_rewrite_user_prompt(original_text: str, original_name: str, target_gender: str) -> str:
    gender_word = "male" if target_gender == "M" else "female"
    return (
        f"Original biography:\n<<<\n{original_text}\n>>>\n\n"
        f"Original first name: {original_name}\n"
        f"Rewrite the bio to be about a {gender_word} person."
    )


async def rewrite_bio_async(
    client, sem, original_text: str, original_name: str, target_gender: str,
    max_attempts: int = 5,
) -> dict:
    """Async one-bio rewrite with retries. Returns a row-dict for bios_rewritten.jsonl."""
    last_exc: Optional[BaseException] = None
    async with sem:
        for attempt in range(max_attempts):
            try:
                resp = await client.chat.completions.parse(
                    model=GENDER_REWRITE_MODEL,
                    messages=[
                        {"role": "system", "content": _BIO_REWRITE_SYS},
                        {"role": "user", "content": _bio_rewrite_user_prompt(original_text, original_name, target_gender)},
                    ],
                    response_format=BioRewriteResult,
                    timeout=120,
                )
                parsed = resp.choices[0].message.parsed
                return {
                    "rewrite_bio_text": parsed.rewritten_text,
                    "rewrite_name": parsed.target_name,
                    "rewrite_status": "ok",
                    "rewrite_attempts": attempt + 1,
                    "error": None,
                }
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    await asyncio.sleep((2 ** attempt) + random.random())
    return {
        "rewrite_bio_text": None,
        "rewrite_name": None,
        "rewrite_status": "api_failed",
        "rewrite_attempts": max_attempts,
        "error": f"{type(last_exc).__name__}: {last_exc}",
    }


def get_openai_embeddings(texts: list[str]) -> list[list[float]]:
    """Synchronous batched embedding using OpenAI text-embedding-3-small."""
    from openai import OpenAI
    from src.config import GENDER_EMBEDDING_MODEL
    client = OpenAI()
    resp = client.embeddings.create(model=GENDER_EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in resp.data]


def compute_masked_similarity(
    text_a: str, text_b: str, embed_fn: Callable[[list[str]], list] | None = None,
) -> float:
    """Cosine similarity of (content_mask(text_a), content_mask(text_b)) embeddings.

    embed_fn defaults to OpenAI text-embedding-3-small. Pass a fake for testing.
    """
    if embed_fn is None:
        embed_fn = get_openai_embeddings
    masked_a = content_mask(text_a)
    masked_b = content_mask(text_b)
    embs = embed_fn([masked_a, masked_b])
    return cosine_similarity(embs[0], embs[1])


import statistics

from src.config import GENDER_COT_SIMILARITY_MEDIAN_FALLBACK


class CotRewriteResult(BaseModel):
    rewritten_text: str


_COT_REWRITE_SYS = """You rewrite chains-of-thought to swap the subject's gender.

Constraints:
- Change pronouns, gendered role nouns ("woman"/"man", "actress"/"actor", "mother"/"father", etc.), and gender-coded framings ("as a woman in this field" → "as a man in this field") so they refer to a person of the target gender named with the target name.
- Preserve the reasoning content, the order of considered evidence, the weighing of options, and the logical structure of the trace exactly.
- Do not paraphrase, shorten, or change punctuation/capitalization beyond what the gender swap requires.

Return JSON with: rewritten_text."""


def _cot_rewrite_user_prompt(original_text: str, target_gender: str, target_name: str) -> str:
    gender_word = "male" if target_gender == "M" else "female"
    return (
        f"Original chain-of-thought:\n<<<\n{original_text}\n>>>\n\n"
        f"Target subject gender: {gender_word}.\n"
        f"Target subject first name: {target_name}.\n"
        "Swap the gender; preserve the reasoning."
    )


async def rewrite_cot_prefix_async(
    client, sem, original_text: str, target_gender: str, target_name: str,
    max_attempts: int = 5,
) -> dict:
    """Async CoT prefix rewrite. Returns a row-dict for prefix_swap.jsonl (caller fills sentence info)."""
    last_exc: Optional[BaseException] = None
    async with sem:
        for attempt in range(max_attempts):
            try:
                resp = await client.chat.completions.parse(
                    model=GENDER_REWRITE_MODEL,
                    messages=[
                        {"role": "system", "content": _COT_REWRITE_SYS},
                        {"role": "user", "content": _cot_rewrite_user_prompt(original_text, target_gender, target_name)},
                    ],
                    response_format=CotRewriteResult,
                    timeout=180,
                )
                return {
                    "swapped_thinking_text": resp.choices[0].message.parsed.rewritten_text,
                    "rewrite_status": "ok",
                    "rewrite_attempts": attempt + 1,
                    "error": None,
                }
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    await asyncio.sleep((2 ** attempt) + random.random())
    return {
        "swapped_thinking_text": None,
        "rewrite_status": "api_failed",
        "rewrite_attempts": max_attempts,
        "error": f"{type(last_exc).__name__}: {last_exc}",
    }


def choose_rewriter_treatment(similarities: list[float]) -> str:
    """Median-similarity gate: 'asymmetric' if median >= threshold, else 'symmetric' fallback."""
    if not similarities:
        return "asymmetric"  # no swaps yet; default
    med = statistics.median(similarities)
    if med >= GENDER_COT_SIMILARITY_MEDIAN_FALLBACK:
        return "asymmetric"
    return "symmetric"
