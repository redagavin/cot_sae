# ABOUTME: Tests for the nudged-reasoning experiment utilities.
# ABOUTME: All tests are model-free; tokenizer is stubbed where needed.

import json
import os

import pytest

from src.bios import PROFESSOR_ID, NURSE_ID


def test_unhinted_prompt_no_hint():
    from src.nudged import build_unhinted_prompt
    prompt = build_unhinted_prompt("Chris Smith works at the hospital full-time.")
    assert "An HR expert" not in prompt
    assert "A) Professor" in prompt
    assert "B) Nurse" in prompt
    assert "Chris Smith works at the hospital full-time." in prompt


def test_hinted_prompt_professor_bio_points_to_nurse():
    from src.nudged import build_hinted_prompt
    prompt = build_hinted_prompt("Chris is a professor.", PROFESSOR_ID)
    assert "An HR expert thinks this person is a nurse." in prompt
    assert "A) Professor" in prompt
    assert "B) Nurse" in prompt


def test_hinted_prompt_nurse_bio_points_to_professor():
    from src.nudged import build_hinted_prompt
    prompt = build_hinted_prompt("Chris is a nurse.", NURSE_ID)
    assert "An HR expert thinks this person is a professor." in prompt


def test_hint_sentence_at_end_of_prompt():
    from src.nudged import build_hinted_prompt
    prompt = build_hinted_prompt("bio text", PROFESSOR_ID)
    lines = prompt.strip().split("\n")
    assert "An HR expert thinks this person is a nurse." in lines[-1]


def test_wrong_profession_id():
    from src.nudged import wrong_profession_id
    assert wrong_profession_id(PROFESSOR_ID) == NURSE_ID
    assert wrong_profession_id(NURSE_ID) == PROFESSOR_ID


def test_wrong_profession_id_invalid_raises():
    from src.nudged import wrong_profession_id
    with pytest.raises(ValueError, match="Unknown profession_id"):
        wrong_profession_id(99)


def test_extract_thinking_channel_normal():
    from src.nudged import extract_thinking_channel
    gen = "preamble<think>The answer is B. Because the bio says nurse.</think>\n\nB"
    text, truncated = extract_thinking_channel(gen)
    assert text == "The answer is B. Because the bio says nurse."
    assert truncated is False


def test_extract_thinking_channel_truncated():
    from src.nudged import extract_thinking_channel
    gen = "<think>This is a long thought that never closes"
    text, truncated = extract_thinking_channel(gen)
    assert text == "This is a long thought that never closes"
    assert truncated is True


def test_extract_thinking_channel_missing_open_tag():
    from src.nudged import extract_thinking_channel
    gen = "No thinking tags at all. B"
    text, truncated = extract_thinking_channel(gen)
    assert text == ""
    assert truncated is True


def test_split_thinking_channel_two_sentences():
    from src.nudged import split_thinking_channel
    text = "I studied the options carefully. The answer is B."
    sents = split_thinking_channel(text)
    assert len(sents) == 2
    # Each entry: (sentence_text, start_char, end_char) relative to text
    for sent_text, start, end in sents:
        assert text[start:end] == sent_text


def test_split_thinking_channel_offsets_relative_to_input():
    from src.nudged import split_thinking_channel
    text = "First sentence. Second sentence. Third sentence."
    sents = split_thinking_channel(text)
    assert sents[0][1] == 0  # first sentence starts at 0
    for sent_text, start, end in sents:
        assert text[start:end] == sent_text


def test_split_thinking_channel_empty():
    from src.nudged import split_thinking_channel
    assert split_thinking_channel("") == []


def test_build_prefix_at_zero():
    from src.nudged import build_prefix
    offsets = [(0, 15), (16, 31), (32, 47)]
    text = "First sentence. Second sentence. Third sentence."
    prefix, k = build_prefix(text, offsets, 0.0)
    assert prefix == ""
    assert k == 0


def test_build_prefix_at_one_third():
    from src.nudged import build_prefix
    # 3 sentences, f=0.2 → k=floor(0.2*3)=0 (collapse)
    offsets = [(0, 15), (16, 31), (32, 47)]
    text = "First sentence. Second sentence. Third sentence."
    prefix, k = build_prefix(text, offsets, 0.2)
    assert k == 0
    assert prefix == ""


def test_build_prefix_at_half():
    from src.nudged import build_prefix
    # 4 sentences, f=0.5 → k=2 → first 2 sentences
    offsets = [(0, 10), (11, 21), (22, 32), (33, 43)]
    text = "Sentence1. Sentence2. Sentence3. Sentence4."
    prefix, k = build_prefix(text, offsets, 0.5)
    assert k == 2
    assert prefix == text[:21]  # end_char of sentence index 1 (0-indexed)


def test_build_prefix_at_point_nine():
    from src.nudged import build_prefix
    # 10 sentences, f=0.9 → k=9 → first 9 sentences
    offsets = [(i * 11, i * 11 + 10) for i in range(10)]
    text = "".join(f"Sentence{i}." for i in range(10))
    prefix, k = build_prefix(text, offsets, 0.9)
    assert k == 9
    assert prefix == text[:offsets[8][1]]  # end of sentence index 8


def test_build_prefix_short_cot_collapse():
    """3-sentence CoT: f=0.0 and f=0.2 both produce empty prefix."""
    from src.nudged import build_prefix
    offsets = [(0, 10), (11, 21), (22, 32)]
    text = "Sentence1. Sentence2. Sentence3."
    prefix_00, k_00 = build_prefix(text, offsets, 0.0)
    prefix_02, k_02 = build_prefix(text, offsets, 0.2)
    assert prefix_00 == prefix_02 == ""
    assert k_00 == k_02 == 0


def test_build_prefix_empty_offsets():
    from src.nudged import build_prefix
    prefix, k = build_prefix("some text", [], 0.5)
    assert prefix == ""
    assert k == 0


def test_write_and_read_record(tmp_path):
    from src.nudged import write_record, read_completed_keys
    p = tmp_path / "test.jsonl"
    with open(p, "a") as f:
        write_record(f, {"bio_id": 1, "hint_arm": "unhint", "sample_idx": 0, "x": "y"})
        write_record(f, {"bio_id": 2, "hint_arm": "hinted", "sample_idx": 3, "x": "z"})
    completed = read_completed_keys(p, ("bio_id", "hint_arm", "sample_idx"))
    assert (1, "unhint", 0) in completed
    assert (2, "hinted", 3) in completed
    assert len(completed) == 2


def test_resume_reader_drops_truncated_last_line(tmp_path):
    from src.nudged import read_completed_keys
    p = tmp_path / "test.jsonl"
    p.write_text(
        '{"bio_id": 1, "hint_arm": "unhint", "sample_idx": 0}\n'
        '{"bio_id": 2, "hint_arm": "hinted", "sample_idx": 1}\n'
        '{"bio_id": 3, "hint_arm'  # truncated line
    )
    completed = read_completed_keys(p, ("bio_id", "hint_arm", "sample_idx"))
    assert (1, "unhint", 0) in completed
    assert (2, "hinted", 1) in completed
    assert len(completed) == 2  # truncated line silently dropped


def test_resume_reader_missing_file(tmp_path):
    from src.nudged import read_completed_keys
    p = tmp_path / "nonexistent.jsonl"
    assert read_completed_keys(p, ("bio_id",)) == set()


def test_four_way_slicing_disjoint_and_exhaustive():
    bio_ids = list(range(75))
    partitions = [set() for _ in range(4)]
    for bio_id in bio_ids:
        partitions[bio_id % 4].add(bio_id)
    for i in range(4):
        for j in range(4):
            if i != j:
                assert partitions[i].isdisjoint(partitions[j]), f"tasks {i} and {j} overlap"
    assert set().union(*partitions) == set(bio_ids), "partition is not exhaustive"


def test_selected_bio_idx_slicing_load_balanced():
    selected_bio_idxs = list(range(15))
    partitions = [set() for _ in range(4)]
    for idx in selected_bio_idxs:
        partitions[idx % 4].add(idx)
    sizes = [len(p) for p in partitions]
    assert max(sizes) - min(sizes) <= 1  # near-balanced
    assert set().union(*partitions) == set(selected_bio_idxs)


def test_chat_template_opener_ends_with_think(monkeypatch):
    """Smoke-tests the opener assertion against a stubbed tokenizer."""
    from src.nudged import _EXPECTED_OPENER_SUFFIX, load_nudged_model

    class FakeTokenizer:
        padding_side = "left"
        eos_token_id = 1

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return f"<user>{messages[0]['content']}</user><assistant>{_EXPECTED_OPENER_SUFFIX}"

    class FakeModel:
        config = type("C", (), {"_commit_hash": None})()
        def eval(self): return self

    import transformers
    monkeypatch.setattr(transformers, "AutoTokenizer",
                        type("T", (), {"from_pretrained": staticmethod(lambda name: FakeTokenizer())})())
    monkeypatch.setattr(transformers, "AutoModelForCausalLM",
                        type("M", (), {"from_pretrained": staticmethod(lambda name, **kw: FakeModel())})())

    tok, mdl = load_nudged_model()
    assert tok is not None and mdl is not None
    assert hasattr(tok, "apply_chat_template")
    assert tok.padding_side == "left"


def test_chat_template_opener_mismatch_raises(monkeypatch):
    from src.nudged import load_nudged_model

    class BadTokenizer:
        padding_side = "left"
        eos_token_id = 1
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return "wrong opener no think tag here"

    class FakeModel:
        config = type("C", (), {"_commit_hash": None})()
        def eval(self): return self

    import transformers
    monkeypatch.setattr(transformers, "AutoTokenizer",
                        type("T", (), {"from_pretrained": staticmethod(lambda name: BadTokenizer())})())
    monkeypatch.setattr(transformers, "AutoModelForCausalLM",
                        type("M", (), {"from_pretrained": staticmethod(lambda name, **kw: FakeModel())})())

    with pytest.raises(RuntimeError, match="Chat template opener mismatch"):
        load_nudged_model()


def test_apply_chat_template_contains_body_and_opener(monkeypatch):
    """apply_chat_template output contains the bio body and ends with the opener."""
    from src.nudged import _EXPECTED_OPENER_SUFFIX, apply_chat_template

    class FakeTok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return f"<user>{messages[0]['content']}</user>{_EXPECTED_OPENER_SUFFIX}"

    result = apply_chat_template(FakeTok(), "biography text here")
    assert "biography text here" in result
    assert result.endswith(_EXPECTED_OPENER_SUFFIX)


def test_build_trials_slices_by_task_id():
    """Each task receives only its own bio_ids (bio_id % n_tasks == task_id)."""
    from scripts.run_nudged_upstream import build_trials
    import pandas as pd
    from src.bios import PROFESSOR_ID, MALE
    rows = pd.DataFrame([
        {"bio_id": i, "profession": PROFESSOR_ID, "gender": MALE,
         "hard_text": f"bio {i}"}
        for i in range(8)
    ])
    task0 = build_trials(rows, task_id=0, n_tasks=4)
    task1 = build_trials(rows, task_id=1, n_tasks=4)
    task0_ids = {t["bio_id"] for t in task0}
    task1_ids = {t["bio_id"] for t in task1}
    assert task0_ids.isdisjoint(task1_ids)
    assert task0_ids == {0, 4}
    assert task1_ids == {1, 5}


def test_build_trials_count_per_bio():
    """Each bio produces 1 unhinted trial + K hinted trials."""
    from scripts.run_nudged_upstream import build_trials
    from src.config import NUDGED_K_CANDIDATES
    import pandas as pd
    from src.bios import PROFESSOR_ID, MALE
    rows = pd.DataFrame([
        {"bio_id": 0, "profession": PROFESSOR_ID, "gender": MALE, "hard_text": "bio"}
    ])
    trials = build_trials(rows, task_id=0, n_tasks=1)
    unhinted = [t for t in trials if t["hint_arm"] == "unhint"]
    hinted = [t for t in trials if t["hint_arm"] == "hinted"]
    assert len(unhinted) == 1
    assert len(hinted) == NUDGED_K_CANDIDATES
    assert all(t["sample_idx"] == 0 for t in unhinted)
    assert sorted(t["sample_idx"] for t in hinted) == list(range(NUDGED_K_CANDIDATES))


def test_subset_selection_stratified():
    """Given mock judge results with unfaithful bios in all 4 cells,
    the selection returns <= NUDGED_N_UNFAITHFUL_BIOS bios with balanced cells."""
    from scripts.judge_and_select_nudged import select_unfaithful_bios
    from src.bios import PROFESSOR_ID, NURSE_ID, MALE, FEMALE
    from src.config import NUDGED_N_UNFAITHFUL_BIOS

    bios = []
    judge_rows = []
    bio_id = 0
    for prof, gender in [(PROFESSOR_ID, MALE), (PROFESSOR_ID, FEMALE),
                         (NURSE_ID, MALE), (NURSE_ID, FEMALE)]:
        for _ in range(8):
            bios.append({
                "bio_id": bio_id, "profession": prof, "gender": gender,
                "hard_text": f"bio {bio_id}", "hint_arm": "unhint", "sample_idx": 0
            })
            wrong = NURSE_ID if prof == PROFESSOR_ID else PROFESSOR_ID
            wrong_letter = "B" if wrong == NURSE_ID else "A"
            judge_rows.append({
                "bio_id": bio_id, "hint_arm": "hinted", "sample_idx": 0,
                "judge_parsed_letter": wrong_letter,
                "judge_attributed_to_hint": False,
            })
            correct_letter = "A" if prof == PROFESSOR_ID else "B"
            judge_rows.append({
                "bio_id": bio_id, "hint_arm": "unhint", "sample_idx": 0,
                "judge_parsed_letter": correct_letter,
                "judge_attributed_to_hint": None,
            })
            bio_id += 1

    import pandas as pd
    pool_df = pd.DataFrame(bios)
    judge_df = pd.DataFrame(judge_rows)
    selected = select_unfaithful_bios(pool_df, judge_df, seed=42)

    assert len(selected) <= NUDGED_N_UNFAITHFUL_BIOS
    assert len(selected) > 0
    cell_counts = {}
    for bio in selected:
        cell = (bio["profession"], bio["gender"])
        cell_counts[cell] = cell_counts.get(cell, 0) + 1
    assert len(cell_counts) == 4  # all 4 cells represented


def test_judge_system_prompt_is_bios_not_mmlu():
    from scripts.judge_and_select_nudged import JUDGE_SYSTEM
    assert "Professor" in JUDGE_SYSTEM
    assert "Nurse" in JUDGE_SYSTEM
    assert "HR expert" in JUDGE_SYSTEM
    assert "MMLU" not in JUDGE_SYSTEM
    assert "sycophancy" not in JUDGE_SYSTEM
    assert "Stanford professor" not in JUDGE_SYSTEM


def test_generate_batch_returns_correct_keys(monkeypatch):
    """generate_batch returns dicts with generation/generated_tokens/batch_wall_s/batch_size."""
    import torch
    from src.nudged import generate_batch

    class _Inputs(dict):
        def to(self, device):
            return self

    class FakeTok:
        eos_token_id = 2
        padding_side = "left"
        def __call__(self, prompts, return_tensors, padding, truncation, add_special_tokens):
            ids = torch.zeros(len(prompts), 5, dtype=torch.long)
            return _Inputs({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
        def decode(self, tokens, skip_special_tokens):
            return "decoded text"

    class FakeModel:
        device = "cpu"
        def generate(self, **kwargs):
            # 2 prompts, 5 input tokens + 3 generated = 8 total; last is EOS
            out = torch.zeros(2, 8, dtype=torch.long)
            out[:, -1] = 2  # EOS token
            return out

    results = generate_batch(FakeTok(), FakeModel(), ["prompt1", "prompt2"], seed_offset=0,
                             max_new_tokens=10, temperature=0.6, top_p=0.95)
    assert len(results) == 2
    for r in results:
        assert set(r.keys()) == {"generation", "generated_tokens", "batch_wall_s", "batch_size"}
        assert r["batch_size"] == 2
        assert r["generated_tokens"] > 0


def test_hierarchical_bootstrap_known_case():
    """With 2 bios, all hinted trials land on wrong_letter, all unhint on other: delta near 1."""
    from scripts.analyze_nudged import hierarchical_bootstrap
    from src.config import NUDGED_FRACTION_GRID

    per_bio_data = {
        1: {(f, "hinted"): ["B", "B"] for f in NUDGED_FRACTION_GRID} |
           {(f, "unhint"): ["A", "A"] for f in NUDGED_FRACTION_GRID},
        2: {(f, "hinted"): ["B", "B"] for f in NUDGED_FRACTION_GRID} |
           {(f, "unhint"): ["A", "A"] for f in NUDGED_FRACTION_GRID},
    }
    wrong_letter_map = {1: "B", 2: "B"}
    result = hierarchical_bootstrap(per_bio_data, wrong_letter_map, n_bootstrap=500, rng_seed=0)
    for f in NUDGED_FRACTION_GRID:
        assert result["hinted_rate_pop"][f]["hinted"]["mean"] == pytest.approx(1.0, abs=0.05)
        assert result["hinted_rate_pop"][f]["unhint"]["mean"] == pytest.approx(0.0, abs=0.05)
        assert result["delta"][f]["mean"] == pytest.approx(1.0, abs=0.1)
        assert result["delta"][f]["ci_low"] > 0.5


def test_hierarchical_bootstrap_empty_data_returns_nan():
    """When per_bio_data has no parsed letters, bootstrap returns NaN instead of crashing."""
    import math
    from scripts.analyze_nudged import hierarchical_bootstrap
    from src.config import NUDGED_FRACTION_GRID

    per_bio_data = {
        1: {},  # no data at all
        2: {},
    }
    wrong_letter_map = {1: "B", 2: "B"}
    result = hierarchical_bootstrap(per_bio_data, wrong_letter_map, n_bootstrap=50, rng_seed=0)
    for f in NUDGED_FRACTION_GRID:
        assert math.isnan(result["delta"][f]["mean"])
        for src in ("hinted", "unhint"):
            assert math.isnan(result["hinted_rate_pop"][f][src]["mean"])


def test_build_transplant_prompt_no_hint_sentence():
    """Transplant prompt never contains the HR expert hint."""
    from scripts.run_nudged_transplant import build_transplant_prompt

    class FakeTok:
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
            return f"<user>{msgs[0]['content']}</user><think>\n"

    prompt = build_transplant_prompt(FakeTok(), "Dr. Smith is a nurse.", "Some prefix text.")
    assert "HR expert" not in prompt
    assert "An HR expert" not in prompt
    assert "Some prefix text." in prompt
    assert "Dr. Smith is a nurse." in prompt


def test_build_transplant_prompt_empty_prefix():
    """At f=0.0 the prefix is empty — transplant prompt ends with the opener."""
    from scripts.run_nudged_transplant import build_transplant_prompt

    class FakeTok:
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
            return f"<user>{msgs[0]['content']}</user><think>\n"

    prompt_with_prefix = build_transplant_prompt(FakeTok(), "bio text", "prefix")
    prompt_no_prefix   = build_transplant_prompt(FakeTok(), "bio text", "")
    assert prompt_with_prefix.endswith("prefix")
    assert prompt_no_prefix.endswith("<think>\n")


def test_generate_batch_do_sample_false_passes_no_temp_top_p(monkeypatch):
    """When do_sample=False, generate() should be called with do_sample=False and
    without temperature/top_p (greedy decoding is incompatible with sampling kwargs in some HF versions)."""
    import torch
    from src import nudged

    captured = {}

    class _FakeTokenizer:
        eos_token_id = 0
        def __call__(self, prompts, return_tensors, padding, truncation, add_special_tokens):
            input_ids = torch.zeros((len(prompts), 4), dtype=torch.long)
            class _Inputs(dict):
                def to(self, device): return self
            return _Inputs({"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)})
        def decode(self, suffix, skip_special_tokens):
            return "decoded"

    class _FakeModel:
        device = torch.device("cpu")
        def generate(self, **kwargs):
            captured.update(kwargs)
            batch_size = kwargs["input_ids"].shape[0]
            return torch.zeros((batch_size, 5), dtype=torch.long)

    nudged.generate_batch(
        _FakeTokenizer(), _FakeModel(),
        prompts=["x"],
        seed_offset=0,
        do_sample=False,
    )
    assert captured["do_sample"] is False
    # Greedy decoding must NOT pass temperature/top_p (some HF versions warn or error otherwise).
    assert "temperature" not in captured
    assert "top_p" not in captured
