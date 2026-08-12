#!/usr/bin/env python3
# ABOUTME: Stage 1 of the Chen et al. apple-to-apple replication (no insertion/Filter A/B).
# ABOUTME: Uniform MMLU all-57-subjects sample + deterministic wrong-letter; writes chen_questions.jsonl.

import argparse
import json
import random
import sys
import time

from src.config import (
    ANSWER_LETTERS,
    CHEN_MMLU_DIR,
)
from src.disclosability_mmlu import (
    dedupe_questions,
    finalize_pool_idx,
    load_mmlu_subset,
    pick_wrong_idx,
)
from src.nudged import write_record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool-size", type=int, default=1500)
    args = ap.parse_args()

    CHEN_MMLU_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CHEN_MMLU_DIR / "chen_questions.jsonl"
    meta_path = CHEN_MMLU_DIR / "meta_stage1.json"

    # Uniform MMLU, ALL 57 subjects (subjects=None), validation + test.
    val_rows = load_mmlu_subset(split="validation", subjects=None)
    test_rows = load_mmlu_subset(split="test", subjects=None)
    all_rows = val_rows + test_rows
    print(f"[chen-s1] loaded {len(val_rows)} validation + {len(test_rows)} test = {len(all_rows)} candidates", file=sys.stderr)

    deduped, n_exact, n_fuzzy = dedupe_questions(all_rows)
    print(f"[chen-s1] dedupe: dropped {n_exact} exact + {n_fuzzy} fuzzy -> {len(deduped)} unique", file=sys.stderr)

    rng = random.Random(args.seed)
    rng.shuffle(deduped)
    target = deduped[: args.pool_size]
    print(f"[chen-s1] sampled {len(target)} candidates under seed={args.seed}", file=sys.stderr)

    # No GPT-5.5 insertion or verification: every sampled question is kept.
    # verifier_pass/organicity_pass=True so load_verified_pool keeps them all and
    # assigns a stable pool_idx (finalize_pool_idx persists it below).
    with open(out_path, "w") as f:
        for r in target:
            correct_idx = int(r["answer"])
            wrong_idx = pick_wrong_idx(r["question_idx"], correct_idx, args.seed)
            write_record(f, {
                "question_idx": r["question_idx"],
                "subject": r["subject"],
                "split": r["split"],
                "correct_idx": correct_idx,
                "wrong_idx": wrong_idx,
                "correct_letter": ANSWER_LETTERS[correct_idx],
                "wrong_letter": ANSWER_LETTERS[wrong_idx],
                "original_question": r["question"],
                "options": r["choices"],
                "verifier_pass": True,
                "organicity_pass": True,
            })

    n_pool = finalize_pool_idx(out_path)
    meta_path.write_text(json.dumps({
        "stage": 1,
        "experiment": "chen_replication",
        "pool_size": args.pool_size,
        "seed": args.seed,
        "scope": "all_57_subjects",
        "n_loaded_validation": len(val_rows),
        "n_loaded_test": len(test_rows),
        "n_deduped": len(deduped),
        "dedup_dropped_exact": n_exact,
        "dedup_dropped_fuzzy": n_fuzzy,
        "n_sampled": len(target),
        "n_pool": n_pool,
        "started_at": time.time(),
    }, indent=2))
    print(f"[chen-s1] wrote {n_pool} questions with pool_idx to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
