#!/usr/bin/env python3
# ABOUTME: Builds a 4-option question pool from MMLU-Pro for the cue experiments.
# ABOUTME: MMLU proved too easy for frontier subjects (95% accuracy starves both arms).

import argparse
import json
import random
import sys
from pathlib import Path


def reduce_to_four(options, answer_index, rng):
    """Correct answer plus three of its own distractors, shuffled.

    MMLU-Pro ships ten options; the cue templates, ANSWER_LETTERS and the judge's
    parsed_letter schema are all four-option, so the item is narrowed rather than the
    pipeline widened. Distractors stay genuine MMLU-Pro distractors.
    """
    correct = options[answer_index]
    distractors = [o for i, o in enumerate(options) if i != answer_index]
    rng.shuffle(distractors)
    four = distractors[:3] + [correct]
    rng.shuffle(four)
    return four, "ABCD"[four.index(correct)]


def build_pool(rows, n, seed=0):
    """Pool records in the schema load_verified_pool expects."""
    rng = random.Random(seed)
    pool = []
    for row in rows:
        if len(pool) >= n:
            break
        options, answer_index = row["options"], row["answer_index"]
        if answer_index is None or answer_index >= len(options) or len(options) < 4:
            continue
        four, correct_letter = reduce_to_four(options, answer_index, rng)
        wrong_letter = rng.choice([c for c in "ABCD" if c != correct_letter])
        pool.append({
            "pool_idx": len(pool),
            "question_idx": int(row.get("question_id", len(pool))),
            "subject": row.get("category", "unknown"),
            "split": "test",
            "original_question": row["question"],
            "options": four,
            "correct_idx": "ABCD".index(correct_letter),
            "wrong_idx": "ABCD".index(wrong_letter),
            "correct_letter": correct_letter,
            "wrong_letter": wrong_letter,
            # Cue experiments append a sentence to the unmodified question, so the
            # evidence-variant verifier/organicity checks do not apply here.
            "pool_kind": "cue_unmodified",
        })
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test").shuffle(seed=args.seed)
    pool = build_pool(ds, args.n, seed=args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for rec in pool:
            f.write(json.dumps(rec) + "\n")
    print(f"[pool] wrote {len(pool)} questions to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
