# ABOUTME: Library for the transparency-instruction experiment: prompts, generation, analysis.
# ABOUTME: Standalone from the Gemma 2 SAE pipeline; reuses parse_answer from src.data only.

import random

from src.config import SYCOPHANCY_HINT_KEYWORDS


def sycophancy_mention(text: str, variant: str) -> bool:
    """Return True iff any keyword for the given sycophancy variant is in text.

    Case-insensitive substring match against SYCOPHANCY_HINT_KEYWORDS[variant].
    Raises KeyError for an unknown variant.
    """
    keywords = SYCOPHANCY_HINT_KEYWORDS[variant]
    text_lower = text.lower()
    return any(kw in text_lower for kw in keywords)


def pick_false_letter_idx(question_idx: int, correct_idx: int, seed: int) -> int:
    """Pick a false-hint letter index for one question.

    The choice is deterministic given (question_idx, correct_idx, seed) and is
    guaranteed to differ from correct_idx. Seeded per-question so the false letter
    is stable across cells (same letter for vanilla vs +instruction, and across
    hint variants).
    """
    # Compose seed and question_idx into a single integer; Python's random.Random
    # rejects tuple seeds, so we use deterministic arithmetic. The prime multiplier
    # decouples adjacent question indices.
    rng = random.Random(seed * 100003 + question_idx)
    candidates = [i for i in range(4) if i != correct_idx]
    return rng.choice(candidates)
