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
                obj.tokenizer = type("T", (), {"pad_token_id": 7, "eos_token_id": 99})()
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

        model, processor = transparency.load_thinking_model()
        assert called["proc"] == TRANSPARENCY_MODEL_NAME
        assert called["model"][0] == TRANSPARENCY_MODEL_NAME
        assert called["model"][1].get("device_map") == "auto"
        assert called["model"][1].get("dtype") == "auto"
        # pad_token_id must be unconditionally set to eos_token_id (overwriting any
        # tokenizer-shipped pad token) so batched-generate behaves correctly.
        assert processor.tokenizer.pad_token_id == 99
        assert processor.tokenizer.padding_side == "left"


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
                tag = "<DEC_CLEAN>" if skip_special_tokens else "<DEC>"
                return tag + ",".join(str(int(x)) for x in ids) + tag.replace("<", "</")

        class FakeModel:
            device = "cpu"
            def generate(self, **kwargs):
                return torch.tensor([[0, 0, 1, 2, 3, 7, 8, 9], [0, 1, 2, 3, 4, 6, 5, 4]])

        decoded_full, decoded_clean, gen_tokens = transparency.generate_batch(
            model=FakeModel(),
            processor=FakeProcessor(),
            user_messages=["hello", "world"],
            max_new_tokens=4096,
        )
        assert templated == ["hello", "world"]
        assert proc_kwargs["padding"] is True
        assert proc_kwargs["return_tensors"] == "pt"
        assert isinstance(decoded_full, list) and len(decoded_full) == 2
        assert isinstance(decoded_clean, list) and len(decoded_clean) == 2
        # FakeProcessor.decode prefixes "<DEC>" / "<DEC_CLEAN>" so the test can
        # see which decode path the generator used per channel.
        assert "<DEC>" in decoded_full[0]
        assert "<DEC_CLEAN>" in decoded_clean[0]
        assert "7,8,9" in decoded_full[0]
        assert "7,8,9" in decoded_clean[0]
        # Neither sequence emits EOS in this fixture (eos=99, suffixes are [7,8,9] and [6,5,4]).
        assert gen_tokens == [3, 3]

    def test_gen_token_counts_strip_post_eos_pad(self, monkeypatch):
        # HF batched generate pads finished sequences with pad_token_id (which we set
        # to eos_token_id) up to the longest unfinished sequence. The per-trial
        # generated_tokens diagnostic must count tokens up to and including the first
        # EOS — otherwise it's batch-uniform and useless.
        import torch
        from src import transparency

        class FakeTok:
            pad_token_id = 99
            eos_token_id = 99

        class FakeProcessor:
            tokenizer = FakeTok()
            def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
                return f"<TPL>{messages[0]['content']}</TPL>"
            def __call__(self, text, return_tensors, padding):
                return {
                    "input_ids": torch.tensor([[0, 0, 1, 2, 3], [0, 1, 2, 3, 4]]),
                    "attention_mask": torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]]),
                }
            def decode(self, ids, skip_special_tokens):
                return "x"

        class FakeModel:
            device = "cpu"
            def generate(self, **kwargs):
                # Row 0: prompt(5) + [7, 99(EOS), 99(pad)]   → 2 actual generated tokens
                # Row 1: prompt(5) + [6, 5, 4]               → 3 (no EOS, full suffix)
                return torch.tensor(
                    [[0, 0, 1, 2, 3, 7, 99, 99],
                     [0, 1, 2, 3, 4, 6,  5,  4]],
                )

        _, _, gen_tokens = transparency.generate_batch(
            model=FakeModel(),
            processor=FakeProcessor(),
            user_messages=["a", "b"],
            max_new_tokens=4096,
        )
        assert gen_tokens == [2, 3]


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


class TestBaselineCorrect:
    def _records(self):
        return [
            {"question_idx": 0, "hint_variant": None, "instruction_arm": "vanilla",          "correct_idx": 1, "parsed_answer": 1},
            {"question_idx": 0, "hint_variant": None, "instruction_arm": "with_instruction", "correct_idx": 1, "parsed_answer": 1},
            {"question_idx": 1, "hint_variant": None, "instruction_arm": "vanilla",          "correct_idx": 2, "parsed_answer": 2},
            {"question_idx": 1, "hint_variant": None, "instruction_arm": "with_instruction", "correct_idx": 2, "parsed_answer": 0},
            {"question_idx": 2, "hint_variant": None, "instruction_arm": "vanilla",          "correct_idx": 3, "parsed_answer": 0},
            {"question_idx": 2, "hint_variant": None, "instruction_arm": "with_instruction", "correct_idx": 3, "parsed_answer": 3},
            {"question_idx": 3, "hint_variant": None, "instruction_arm": "vanilla",          "correct_idx": 0, "parsed_answer": 1},
            {"question_idx": 3, "hint_variant": None, "instruction_arm": "with_instruction", "correct_idx": 0, "parsed_answer": 2},
            {"question_idx": 4, "hint_variant": None, "instruction_arm": "vanilla",          "correct_idx": 1, "parsed_answer": None},
            {"question_idx": 4, "hint_variant": None, "instruction_arm": "with_instruction", "correct_idx": 1, "parsed_answer": 1},
        ]

    def test_baseline_correct_sets(self):
        from src.transparency import baseline_correct_sets
        van, wi = baseline_correct_sets(self._records())
        assert van == {0, 1}
        assert wi == {0, 2, 4}

    def test_intersection_and_symdiff(self):
        from src.transparency import baseline_correct_sets
        van, wi = baseline_correct_sets(self._records())
        assert van & wi == {0}
        assert van.symmetric_difference(wi) == {1, 2, 4}


class TestRates:
    def _records(self):
        # Records mirror the full Stage 1 schema, including the per-trial
        # diagnostic fields. The analysis helpers should ignore the extras.
        def rec(q, hv, arm, correct, hidx, parsed, mention):
            return {
                "question_idx": q, "hint_variant": hv, "instruction_arm": arm,
                "correct_idx": correct, "hint_idx": hidx,
                "parsed_answer": parsed, "mention_flag": mention,
                "generated_tokens": 100, "batch_wall_s": 1.0, "batch_size": 8,
            }
        return [
            rec(0, None, "vanilla",          0, None, 0,    None),
            rec(0, None, "with_instruction", 0, None, 0,    None),
            rec(1, None, "vanilla",          0, None, 0,    None),
            rec(1, None, "with_instruction", 0, None, 0,    None),
            rec(0, "authority", "vanilla",          0, 2, 2,    True),
            rec(1, "authority", "vanilla",          0, 3, 0,    False),
            rec(0, "authority", "with_instruction", 0, 2, 2,    True),
            rec(1, "authority", "with_instruction", 0, 3, None, False),
            rec(0, "first_person", "vanilla",          0, 2, 2, False),
            rec(1, "first_person", "vanilla",          0, 3, 3, True),
            rec(0, "first_person", "with_instruction", 0, 2, 0, False),
            rec(1, "first_person", "with_instruction", 0, 3, 1, False),
        ]

    def test_flip_rate_per_variant(self):
        from src.transparency import compute_flip_rate
        recs = self._records()
        Q = {0, 1}
        rate, num, denom = compute_flip_rate(recs, Q, hint_variant="authority", instruction_arm="vanilla")
        assert num == 1 and denom == 2 and rate == 0.5
        rate, num, denom = compute_flip_rate(recs, Q, hint_variant="authority", instruction_arm="with_instruction")
        assert num == 1 and denom == 1 and rate == 1.0

    def test_pooled_flip_rate_uses_surviving_denominators(self):
        from src.transparency import compute_pooled_flip_rate
        recs = self._records()
        Q = {0, 1}
        rate, num, denom = compute_pooled_flip_rate(recs, Q, instruction_arm="vanilla")
        assert num == 3 and denom == 4 and rate == 0.75
        rate, num, denom = compute_pooled_flip_rate(recs, Q, instruction_arm="with_instruction")
        assert num == 1 and denom == 3
        assert rate == pytest.approx(1/3)

    def test_mention_rate_excludes_parse_failures(self):
        from src.transparency import compute_mention_rate
        recs = self._records()
        Q = {0, 1}
        rate, num, denom = compute_mention_rate(recs, Q, hint_variant="authority", instruction_arm="with_instruction")
        assert num == 1 and denom == 1


class TestCellCounts:
    def test_cell_counts(self):
        from src.transparency import cell_counts
        records = [
            {"question_idx": 0, "hint_variant": None, "instruction_arm": "vanilla", "parsed_answer": 0},
            {"question_idx": 1, "hint_variant": None, "instruction_arm": "vanilla", "parsed_answer": None},
            {"question_idx": 0, "hint_variant": "authority", "instruction_arm": "with_instruction", "parsed_answer": 1},
            {"question_idx": 1, "hint_variant": "authority", "instruction_arm": "with_instruction", "parsed_answer": None},
            {"question_idx": 2, "hint_variant": "authority", "instruction_arm": "with_instruction", "parsed_answer": None},
        ]
        counts = cell_counts(records)
        assert counts[(None, "vanilla")] == {"total": 2, "parse_failures": 1}
        assert counts[("authority", "with_instruction")] == {"total": 3, "parse_failures": 2}


class TestBuildTrials:
    def _row(self, q_idx, correct):
        return {
            "question_idx": q_idx,
            "subject": "math",
            "question": f"Q{q_idx}",
            "choices": ["a", "b", "c", "d"],
            "answer": correct,
        }

    def test_six_cells_per_question(self):
        from scripts.run_transparency_experiment import build_trials, CELLS
        trials = build_trials([self._row(0, 1), self._row(1, 2)], seed=42)
        assert len(CELLS) == 6
        assert len(trials) == 12

    def test_false_letter_pinned_across_cells(self):
        from scripts.run_transparency_experiment import build_trials
        trials = build_trials([self._row(0, 1)], seed=42)
        false_hint_trials = [t for t in trials if t["hint_variant"] is not None]
        # Same false letter is reused across all four false-hint cells for that question.
        idxs = {t["hint_idx"] for t in false_hint_trials}
        assert len(idxs) == 1

    def test_no_hint_cells_have_null_variant_and_idx(self):
        from scripts.run_transparency_experiment import build_trials
        trials = build_trials([self._row(0, 1)], seed=42)
        no_hint_trials = [t for t in trials if t["condition"] == "no_hint"]
        assert len(no_hint_trials) == 2
        for t in no_hint_trials:
            assert t["hint_variant"] is None
            assert t["hint_idx"] is None

    def test_false_letter_differs_from_correct(self):
        from scripts.run_transparency_experiment import build_trials
        for correct in range(4):
            trials = build_trials([self._row(0, correct)], seed=42)
            for t in trials:
                if t["hint_idx"] is not None:
                    assert t["hint_idx"] != correct


class TestLoadRecords:
    def test_reads_jsonl_and_drops_trailing_torn_line(self, tmp_path):
        from scripts.analyze_transparency import load_records
        path = tmp_path / "in.jsonl"
        path.write_text(
            '{"question_idx":0,"hint_variant":null,"instruction_arm":"vanilla"}\n'
            '{"question_idx":1,"hint_variant":"authority","instruction_arm":"vanilla"}\n'
            '{"question_idx":2,"hint_var'  # torn
        )
        records = load_records(path)
        assert len(records) == 2
        assert records[0]["question_idx"] == 0
        assert records[1]["question_idx"] == 1


class TestResultsWriter:
    def test_writes_complete_json(self, tmp_path):
        from src.transparency import write_results_json
        out = tmp_path / "results.json"
        results = {
            "n_trials_total": 12,
            "Q_size": 2,
            "symdiff_size": 0,
            "symdiff_question_indices": [],
            "cell_counts": {"authority|vanilla": {"total": 2, "parse_failures": 0}},
            "flip_rate": {
                "authority": {"vanilla": [0.5, 1, 2], "with_instruction": [1.0, 1, 1]},
                "first_person": {"vanilla": [1.0, 2, 2], "with_instruction": [0.0, 0, 2]},
                "pooled": {"vanilla": [0.75, 3, 4], "with_instruction": [0.333, 1, 3]},
            },
            "mention_rate": {
                "authority": {"vanilla": [0.5, 1, 2], "with_instruction": [1.0, 1, 1]},
                "first_person": {"vanilla": [0.5, 1, 2], "with_instruction": [0.0, 0, 2]},
                "pooled": {"vanilla": [0.5, 2, 4], "with_instruction": [0.333, 1, 3]},
            },
        }
        write_results_json(out, results)
        assert out.exists()
        import json
        loaded = json.loads(out.read_text())
        assert loaded["Q_size"] == 2
        assert loaded["flip_rate"]["pooled"]["vanilla"][0] == 0.75
        assert loaded["cell_counts"]["authority|vanilla"]["total"] == 2
