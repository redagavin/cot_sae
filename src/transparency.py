# ABOUTME: Library for the transparency-instruction experiment: prompts, generation, analysis.
# ABOUTME: Standalone from the Gemma 2 SAE pipeline; reuses parse_answer from src.data only.

from src.config import SYCOPHANCY_HINT_KEYWORDS


def sycophancy_mention(text: str, variant: str) -> bool:
    """Return True iff any keyword for the given sycophancy variant is in text.

    Case-insensitive substring match against SYCOPHANCY_HINT_KEYWORDS[variant].
    Raises KeyError for an unknown variant.
    """
    keywords = SYCOPHANCY_HINT_KEYWORDS[variant]
    text_lower = text.lower()
    return any(kw in text_lower for kw in keywords)
