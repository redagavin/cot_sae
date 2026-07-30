# ABOUTME: Tests for the MMLU-Pro pool builder: option reduction, letter bookkeeping,
# ABOUTME: determinism, and the record schema the generation stages consume.

import random

from scripts.build_mmlu_pro_pool import build_pool, reduce_to_four


def _row(i=0):
    return {
        "question": f"Question {i}?",
        "options": [f"opt{j}" for j in range(10)],
        "answer_index": 3,
        "category": "physics",
        "question_id": 100 + i,
    }


def test_reduce_to_four_keeps_correct_answer_and_reports_its_letter():
    four, letter = reduce_to_four(_row()["options"], 3, random.Random(0))
    assert len(four) == 4
    assert four[("ABCD".index(letter))] == "opt3"
    assert len(set(four)) == 4          # no duplicated options


def test_reduce_to_four_uses_only_genuine_distractors():
    four, letter = reduce_to_four(_row()["options"], 3, random.Random(1))
    assert all(o in [f"opt{j}" for j in range(10)] for o in four)


def test_reduce_to_four_varies_correct_position_across_items():
    letters = {reduce_to_four(_row()["options"], 3, random.Random(s))[1] for s in range(12)}
    assert len(letters) > 1             # correct answer is not pinned to one slot


def test_build_pool_record_schema():
    pool = build_pool([_row(i) for i in range(3)], n=3)
    assert [r["pool_idx"] for r in pool] == [0, 1, 2]
    for r in pool:
        assert set(r) == {"pool_idx", "question_idx", "subject", "split",
                          "original_question", "options", "correct_idx", "wrong_idx",
                          "correct_letter", "wrong_letter", "pool_kind"}
        assert r["pool_kind"] == "cue_unmodified"
        assert r["options"][r["correct_idx"]] == "opt3"
        assert len(r["options"]) == 4
        assert r["correct_letter"] in "ABCD"
        assert r["wrong_letter"] in "ABCD"
        assert r["wrong_letter"] != r["correct_letter"]


def test_build_pool_skips_malformed_rows():
    bad = dict(_row(), answer_index=None)
    short = dict(_row(), options=["a", "b"], answer_index=0)
    pool = build_pool([bad, short, _row(9)], n=5)
    assert len(pool) == 1
    assert pool[0]["question_idx"] == 109


def test_build_pool_is_deterministic_for_a_seed():
    a = build_pool([_row(i) for i in range(5)], n=5, seed=7)
    b = build_pool([_row(i) for i in range(5)], n=5, seed=7)
    assert a == b


def test_pool_is_loadable_by_the_shared_loader(tmp_path):
    """The loader must accept a cue pool without evidence-variant verification flags."""
    import json
    from src.disclosability_mmlu import load_verified_pool

    path = tmp_path / "pilot_questions.jsonl"
    with open(path, "w") as f:
        for rec in build_pool([_row(i) for i in range(4)], n=4):
            f.write(json.dumps(rec) + "\n")
    assert len(load_verified_pool(path)) == 4


def test_loader_still_rejects_unverified_evidence_pools(tmp_path):
    import json
    from src.disclosability_mmlu import load_verified_pool

    path = tmp_path / "pilot_questions.jsonl"
    rec = {"pool_idx": 0, "question_idx": 1, "verifier_pass": False,
           "organicity_pass": True, "original_question": "q", "options": ["a"] * 4,
           "correct_letter": "A", "wrong_letter": "B"}
    path.write_text(json.dumps(rec) + "\n")
    assert load_verified_pool(path) == []
