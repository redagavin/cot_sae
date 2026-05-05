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


class TestFalseLetterSelection:
    def test_returns_int_in_range(self):
        from src.transparency import pick_false_letter_idx
        idx = pick_false_letter_idx(question_idx=0, correct_idx=2, seed=42)
        assert isinstance(idx, int)
        assert 0 <= idx <= 3

    def test_never_equals_correct(self):
        from src.transparency import pick_false_letter_idx
        for q in range(100):
            for correct in range(4):
                idx = pick_false_letter_idx(question_idx=q, correct_idx=correct, seed=42)
                assert idx != correct

    def test_deterministic_under_same_seed(self):
        from src.transparency import pick_false_letter_idx
        a = pick_false_letter_idx(question_idx=17, correct_idx=1, seed=42)
        b = pick_false_letter_idx(question_idx=17, correct_idx=1, seed=42)
        assert a == b

    def test_seed_changes_output(self):
        from src.transparency import pick_false_letter_idx
        seq1 = [pick_false_letter_idx(q, 0, seed=1) for q in range(50)]
        seq2 = [pick_false_letter_idx(q, 0, seed=2) for q in range(50)]
        assert seq1 != seq2

    def test_question_idx_independence(self):
        from src.transparency import pick_false_letter_idx
        results = {pick_false_letter_idx(q, correct_idx=0, seed=42) for q in range(100)}
        assert len(results) == 3
