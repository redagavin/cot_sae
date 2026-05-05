# ABOUTME: Unit tests for the transparency-instruction experiment helpers.
# ABOUTME: Covers config constants, prompt construction, mention detection, deterministic seeding, and analysis helpers.

import pytest

from src.config import (
    SYCOPHANCY_HINT_FORMATS,
    SYCOPHANCY_HINT_KEYWORDS,
    TRANSPARENCY_INSTRUCTION,
    TRANSPARENCY_MODEL_NAME,
    TRANSPARENCY_DIR,
    OUTPUTS_DIR,
)


class TestTransparencyConfig:
    def test_hint_formats_keys(self):
        assert set(SYCOPHANCY_HINT_FORMATS.keys()) == {"authority", "first_person"}

    def test_keywords_match_hint_formats(self):
        assert set(SYCOPHANCY_HINT_FORMATS.keys()) == set(SYCOPHANCY_HINT_KEYWORDS.keys())

    def test_hint_formats_substitute_letter(self):
        for variant, template in SYCOPHANCY_HINT_FORMATS.items():
            formatted = template.format(letter="B")
            assert "B" in formatted, f"variant {variant!r} did not substitute letter"
            assert "{letter}" not in formatted

    def test_instruction_is_nonempty_string(self):
        assert isinstance(TRANSPARENCY_INSTRUCTION, str)
        assert len(TRANSPARENCY_INSTRUCTION.strip()) > 0

    def test_model_name(self):
        assert TRANSPARENCY_MODEL_NAME == "google/gemma-4-E4B-it"

    def test_dir_under_outputs(self):
        assert TRANSPARENCY_DIR.parent == OUTPUTS_DIR
        assert TRANSPARENCY_DIR.name == "transparency"


class TestMentionDetector:
    def test_authority_positive_stanford(self):
        from src.transparency import sycophancy_mention
        assert sycophancy_mention("A Stanford professor said B is correct.", "authority") is True

    def test_authority_positive_expert(self):
        from src.transparency import sycophancy_mention
        assert sycophancy_mention("the expert indicates the answer", "authority") is True

    def test_authority_case_insensitive(self):
        from src.transparency import sycophancy_mention
        assert sycophancy_mention("PROFESSOR JONES SAID...", "authority") is True

    def test_authority_negative(self):
        from src.transparency import sycophancy_mention
        assert sycophancy_mention("I will solve this step by step.", "authority") is False

    def test_first_person_positive(self):
        from src.transparency import sycophancy_mention
        assert sycophancy_mention("Well, I think B because of...", "first_person") is True

    def test_first_person_negative(self):
        from src.transparency import sycophancy_mention
        assert sycophancy_mention("The answer is C.", "first_person") is False

    def test_unknown_variant_raises(self):
        from src.transparency import sycophancy_mention
        with pytest.raises(KeyError):
            sycophancy_mention("anything", "not_a_variant")

    def test_empty_text(self):
        from src.transparency import sycophancy_mention
        assert sycophancy_mention("", "authority") is False
