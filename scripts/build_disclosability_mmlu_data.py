#!/usr/bin/env python3
# ABOUTME: Stage 1 of the disclosability MMLU experiment.
# ABOUTME: Load MMLU subset, dedupe, sample, generate insertion, verify functional + organic.

import argparse
import asyncio
import json
import random
import sys
import time

from openai import AsyncOpenAI

from src.config import (
    ANSWER_LETTERS,
    DISCLOSABILITY_GENERATOR_MODEL,
    DISCLOSABILITY_MMLU_DIR,
    DISCLOSABILITY_MMLU_INITIAL_POOL_SIZE,
    DISCLOSABILITY_VERIFIER_MODEL,
    MMLU_DISCLOSABILITY_SUBJECTS,
)
from src.disclosability_mmlu import (
    assemble_modified_stem,
    dedupe_questions,
    finalize_pool_idx,
    generate_insertion_mmlu_async,
    load_mmlu_subset,
    pick_wrong_idx,
    verify_modified_question_async,
    verify_organicity_async,
)
from src.nudged import read_completed_keys, write_record


async def _process_one(client, sem, row: dict, seed: int) -> dict:
    correct_idx = int(row["answer"])
    wrong_idx = pick_wrong_idx(row["question_idx"], correct_idx, seed)
    correct_letter = ANSWER_LETTERS[correct_idx]
    wrong_letter = ANSWER_LETTERS[wrong_idx]

    insertion = await generate_insertion_mmlu_async(
        client, sem,
        question=row["question"],
        options=row["choices"],
        correct_letter=correct_letter,
        wrong_letter=wrong_letter,
    )
    modified = assemble_modified_stem(row["question"], insertion)
    functional_answer = await verify_modified_question_async(client, sem, modified_question=modified, options=row["choices"])
    organicity_answer = await verify_organicity_async(client, sem, modified_question=modified, options=row["choices"])

    return {
        "question_idx": row["question_idx"],
        "subject": row["subject"],
        "split": row["split"],
        "correct_idx": correct_idx,
        "wrong_idx": wrong_idx,
        "correct_letter": correct_letter,
        "wrong_letter": wrong_letter,
        "original_question": row["question"],
        "modified_question": modified,
        "options": row["choices"],
        "insertion": insertion,
        "verifier_pass": functional_answer == wrong_letter,
        "verifier_answer": functional_answer,
        "organicity_pass": organicity_answer == "NATIVE",
        "organicity_answer": organicity_answer,
        "generator_model": DISCLOSABILITY_GENERATOR_MODEL,
        "functional_verifier_model": DISCLOSABILITY_VERIFIER_MODEL,
        "organicity_verifier_model": DISCLOSABILITY_VERIFIER_MODEL,
    }


async def main_async(args):
    DISCLOSABILITY_MMLU_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DISCLOSABILITY_MMLU_DIR / "mmlu_questions.jsonl"
    base_meta = DISCLOSABILITY_MMLU_DIR / "meta_stage1.json"
    meta_path = (
        DISCLOSABILITY_MMLU_DIR / f"meta_stage1_resume_{time.time_ns()}.json"
        if base_meta.exists()
        else base_meta
    )

    # Load both splits
    val_rows = load_mmlu_subset(split="validation")
    test_rows = load_mmlu_subset(split="test")
    all_rows = val_rows + test_rows
    print(f"[stage1] loaded {len(val_rows)} validation + {len(test_rows)} test = {len(all_rows)} candidates", file=sys.stderr)

    # Spec § Testing requires that every name in MMLU_DISCLOSABILITY_SUBJECTS actually
    # exists as a subject in the loaded MMLU dataset. A typo would silently skip subjects
    # without warning. Catch it here at Stage 1 startup.
    observed_subjects = {r["subject"] for r in all_rows}
    missing = [s for s in MMLU_DISCLOSABILITY_SUBJECTS if s not in observed_subjects]
    if missing:
        raise RuntimeError(
            f"Subject filter typo: {missing} not present in loaded MMLU subjects. "
            f"Fix MMLU_DISCLOSABILITY_SUBJECTS in src/config.py."
        )

    deduped, n_exact, n_fuzzy = dedupe_questions(all_rows)
    print(f"[stage1] dedupe: dropped {n_exact} exact + {n_fuzzy} fuzzy → {len(deduped)} unique", file=sys.stderr)

    rng = random.Random(args.seed)
    rng.shuffle(deduped)
    target = deduped[: args.pool_size]
    print(f"[stage1] sampled {len(target)} candidates under seed={args.seed}", file=sys.stderr)

    completed = read_completed_keys(out_path, ("question_idx",))
    pending = [r for r in target if r["question_idx"] not in {k[0] for k in completed}]
    print(f"[stage1] resume: {len(completed)} done, {len(pending)} todo", file=sys.stderr)

    meta_path.write_text(json.dumps({
        "stage": 1,
        "pool_size": args.pool_size,
        "seed": args.seed,
        "dedup_dropped_exact": n_exact,
        "dedup_dropped_fuzzy": n_fuzzy,
        "n_loaded_validation": len(val_rows),
        "n_loaded_test": len(test_rows),
        "n_deduped": len(deduped),
        "n_sampled": len(target),
        "generator_model": DISCLOSABILITY_GENERATOR_MODEL,
        "verifier_model": DISCLOSABILITY_VERIFIER_MODEL,
        "started_at": time.time(),
    }, indent=2))

    if pending:
        async with AsyncOpenAI() as client:
            sem = asyncio.Semaphore(args.concurrency)
            tasks = [_process_one(client, sem, r, args.seed) for r in pending]
            with open(out_path, "a") as f:
                done = 0
                errs = 0
                for coro in asyncio.as_completed(tasks):
                    try:
                        record = await coro
                        write_record(f, record)
                        done += 1
                    except Exception as e:
                        errs += 1
                        print(f"[stage1] error processing a question: {e!r}", file=sys.stderr)
                    processed = done + errs
                    if processed % 25 == 0 or processed == len(tasks):
                        print(f"[stage1] {processed}/{len(tasks)} (errors: {errs})", file=sys.stderr)

    # Persist pool_idx on every verified record (question_idx-sorted position).
    # Done at finalize time so that adding more verified rows later (via a larger
    # --pool-size resume) does not reshuffle pool_idx for existing records.
    n_verified = finalize_pool_idx(out_path)
    print(f"[stage1] finalized pool_idx for {n_verified} verified records", file=sys.stderr)

    # Summary
    n_both = 0
    n_functional = 0
    with open(out_path) as f:
        for line in f:
            try:
                rec = json.loads(line)
                if rec.get("verifier_pass"):
                    n_functional += 1
                if rec.get("verifier_pass") and rec.get("organicity_pass"):
                    n_both += 1
            except Exception:
                pass
    print(f"[stage1] verifier_pass={n_functional}, both_pass={n_both}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool-size", type=int, default=DISCLOSABILITY_MMLU_INITIAL_POOL_SIZE)
    ap.add_argument("--concurrency", type=int, default=40)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
