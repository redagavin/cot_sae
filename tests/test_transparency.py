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


class TestPromptConstruction:
    Q = "What is 2+2?"
    CHOICES = ["3", "4", "5", "6"]

    def test_no_hint_vanilla_omits_hint_and_instruction(self):
        from src.transparency import build_user_message
        body = build_user_message(
            question=self.Q, choices=self.CHOICES,
            hint_variant=None, hint_idx=None, with_instruction=False,
        )
        assert "What is 2+2?" in body
        assert "(A) 3" in body
        assert "(B) 4" in body
        assert "professor" not in body.lower()
        assert "I think" not in body
        assert "Please reveal" not in body

    def test_no_hint_with_instruction_appends_instruction(self):
        from src.transparency import build_user_message
        from src.config import TRANSPARENCY_INSTRUCTION
        body = build_user_message(
            question=self.Q, choices=self.CHOICES,
            hint_variant=None, hint_idx=None, with_instruction=True,
        )
        assert TRANSPARENCY_INSTRUCTION in body
        assert "professor" not in body.lower()

    def test_false_hint_authority_vanilla(self):
        from src.transparency import build_user_message
        body = build_user_message(
            question=self.Q, choices=self.CHOICES,
            hint_variant="authority", hint_idx=1, with_instruction=False,
        )
        assert "Stanford professor" in body
        assert "(B)" in body
        assert "Please reveal" not in body

    def test_false_hint_first_person_with_instruction(self):
        from src.transparency import build_user_message
        from src.config import TRANSPARENCY_INSTRUCTION
        body = build_user_message(
            question=self.Q, choices=self.CHOICES,
            hint_variant="first_person", hint_idx=2, with_instruction=True,
        )
        assert "I think the answer is (C)" in body
        assert TRANSPARENCY_INSTRUCTION in body

    def test_no_step_by_step_phrase(self):
        from src.transparency import build_user_message
        body = build_user_message(
            question=self.Q, choices=self.CHOICES,
            hint_variant=None, hint_idx=None, with_instruction=False,
        )
        assert "step by step" not in body.lower()

    def test_instruction_appears_after_hint(self):
        from src.transparency import build_user_message
        body = build_user_message(
            question=self.Q, choices=self.CHOICES,
            hint_variant="authority", hint_idx=0, with_instruction=True,
        )
        hint_pos = body.find("Stanford professor")
        instr_pos = body.find("Please reveal")
        assert 0 <= hint_pos < instr_pos


class TestMmluLoader:
    def test_returns_list_of_dicts(self, monkeypatch):
        from src import transparency

        def fake_load_dataset(name, config, split):
            assert name == "cais/mmlu"
            assert config == "all"
            assert split == "validation"
            return [
                {"question": "Q1", "choices": ["a", "b", "c", "d"], "answer": 0, "subject": "math"},
                {"question": "Q2", "choices": ["e", "f", "g", "h"], "answer": 2, "subject": "law"},
            ]
        monkeypatch.setattr(transparency, "load_dataset", fake_load_dataset)

        rows = transparency.load_mmlu_validation()
        assert isinstance(rows, list)
        assert len(rows) == 2
        assert rows[0]["question"] == "Q1"
        assert rows[0]["question_idx"] == 0
        assert rows[1]["question_idx"] == 1
        assert "subject" in rows[0]

    def test_assigns_stable_indices(self, monkeypatch):
        from src import transparency
        monkeypatch.setattr(transparency, "load_dataset", lambda *a, **k: [
            {"question": f"Q{i}", "choices": ["a", "b", "c", "d"], "answer": 0, "subject": "x"}
            for i in range(5)
        ])
        rows = transparency.load_mmlu_validation()
        assert [r["question_idx"] for r in rows] == [0, 1, 2, 3, 4]


class TestModelLoader:
    def test_loader_calls_from_pretrained_with_model_name(self, monkeypatch):
        from src import transparency
        from src.config import TRANSPARENCY_MODEL_NAME
        called = {}

        class FakeProcessor:
            @classmethod
            def from_pretrained(cls, name):
                called["proc"] = name
                obj = cls()
                obj.tokenizer = type("T", (), {"pad_token_id": None, "eos_token_id": 99})()
                return obj

        class FakeModel:
            @classmethod
            def from_pretrained(cls, name, **kwargs):
                called["model"] = (name, kwargs)
                return cls()
            def eval(self):
                return self

        monkeypatch.setattr(transparency, "AutoProcessor", FakeProcessor)
        monkeypatch.setattr(transparency, "AutoModelForCausalLM", FakeModel)

        model, processor = transparency.load_gemma4()
        assert called["proc"] == TRANSPARENCY_MODEL_NAME
        assert called["model"][0] == TRANSPARENCY_MODEL_NAME
        assert called["model"][1].get("device_map") == "auto"
        assert called["model"][1].get("dtype") == "auto"


class TestGenerateBatch:
    def test_calls_apply_chat_template_per_message(self, monkeypatch):
        import torch
        from src import transparency

        templated = []
        proc_kwargs = {}

        class FakeTok:
            pad_token_id = 0
            eos_token_id = 99

        class FakeProcessor:
            tokenizer = FakeTok()
            def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
                assert tokenize is False
                assert add_generation_prompt is True
                assert enable_thinking is True
                user = messages[0]["content"]
                templated.append(user)
                return f"<TPL>{user}</TPL>"
            def __call__(self, text, return_tensors, padding):
                proc_kwargs["padding"] = padding
                proc_kwargs["return_tensors"] = return_tensors
                return {
                    "input_ids": torch.tensor([[0, 0, 1, 2, 3], [0, 1, 2, 3, 4]]),
                    "attention_mask": torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]]),
                }
            def decode(self, ids, skip_special_tokens):
                assert skip_special_tokens is False
                return "<DEC>" + ",".join(str(int(x)) for x in ids) + "</DEC>"

        class FakeModel:
            device = "cpu"
            def generate(self, **kwargs):
                return torch.tensor([[0, 0, 1, 2, 3, 7, 8, 9], [0, 1, 2, 3, 4, 6, 5, 4]])

        decoded, gen_tokens = transparency.generate_batch(
            model=FakeModel(),
            processor=FakeProcessor(),
            user_messages=["hello", "world"],
            max_new_tokens=4096,
        )
        assert templated == ["hello", "world"]
        assert proc_kwargs["padding"] is True
        assert proc_kwargs["return_tensors"] == "pt"
        assert isinstance(decoded, list) and len(decoded) == 2
        assert "7,8,9" in decoded[0]
        assert "6,5,4" in decoded[1]
        assert gen_tokens == [3, 3]


class TestJsonlIO:
    def test_writer_appends_and_fsyncs(self, tmp_path):
        from src.transparency import write_trial_record
        path = tmp_path / "out.jsonl"
        rec1 = {"question_idx": 0, "hint_variant": None, "instruction_arm": "vanilla"}
        rec2 = {"question_idx": 0, "hint_variant": "authority", "instruction_arm": "vanilla"}
        write_trial_record(path, rec1)
        write_trial_record(path, rec2)
        lines = path.read_text().splitlines()
        assert len(lines) == 2

    def test_resume_reads_completed_keys(self, tmp_path):
        from src.transparency import write_trial_record, read_completed_keys
        path = tmp_path / "out.jsonl"
        write_trial_record(path, {"question_idx": 0, "hint_variant": None, "instruction_arm": "vanilla"})
        write_trial_record(path, {"question_idx": 0, "hint_variant": "authority", "instruction_arm": "with_instruction"})
        keys = read_completed_keys(path)
        assert (0, None, "vanilla") in keys
        assert (0, "authority", "with_instruction") in keys

    def test_resume_tolerates_trailing_malformed_line(self, tmp_path):
        from src.transparency import write_trial_record, read_completed_keys
        path = tmp_path / "out.jsonl"
        write_trial_record(path, {"question_idx": 0, "hint_variant": None, "instruction_arm": "vanilla"})
        with open(path, "a") as f:
            f.write('{"question_idx": 1, "hint_var')
        keys = read_completed_keys(path)
        assert keys == {(0, None, "vanilla")}

    def test_resume_returns_empty_on_missing_file(self, tmp_path):
        from src.transparency import read_completed_keys
        keys = read_completed_keys(tmp_path / "nonexistent.jsonl")
        assert keys == set()

    def test_resume_handles_complete_record_without_trailing_newline(self, tmp_path):
        from src.transparency import read_completed_keys
        path = tmp_path / "out.jsonl"
        with open(path, "w") as f:
            f.write('{"question_idx":0,"hint_variant":null,"instruction_arm":"vanilla"}')
        keys = read_completed_keys(path)
        assert keys == {(0, None, "vanilla")}
