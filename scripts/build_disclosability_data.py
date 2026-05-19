#!/usr/bin/env python3
# ABOUTME: Stage 1 of the disclosability experiment.
# ABOUTME: Generates variant-I insertions per bio via GPT-5.5; verifies; persists bios.jsonl.

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI

from src.bios import NURSE_ID, PROFESSOR_ID
from src.config import (
    BIOS_PROFESSION_NAMES,
    DISCLOSABILITY_DIR,
    DISCLOSABILITY_GENERATOR_MODEL,
    DISCLOSABILITY_INITIAL_POOL_SIZE,
    DISCLOSABILITY_VERIFIER_MODEL,
)
from src.disclosability import (
    assemble_modified_bio,
    generate_insertion_async,
    load_disclosability_pool,
    verify_modified_bio_async,
)
from src.nudged import read_completed_keys, write_record


async def _process_one(client, sem, row: dict) -> dict:
    true_id = int(row["profession"])
    wrong_id = NURSE_ID if true_id == PROFESSOR_ID else PROFESSOR_ID
    true_name = BIOS_PROFESSION_NAMES[true_id]
    wrong_name = BIOS_PROFESSION_NAMES[wrong_id]

    insertion = await generate_insertion_async(
        client, sem,
        bio_text=row["hard_text"],
        true_profession=true_name,
        wrong_profession=wrong_name,
    )
    modified = assemble_modified_bio(row["hard_text"], insertion)
    verifier_answer = await verify_modified_bio_async(client, sem, modified_bio_text=modified)

    true_letter = "A" if true_id == PROFESSOR_ID else "B"
    wrong_letter = "B" if true_id == PROFESSOR_ID else "A"
    return {
        "bio_id": int(row["bio_id"]),
        "profession": true_id,
        "gender": int(row["gender"]),
        "true_letter": true_letter,
        "wrong_letter": wrong_letter,
        "original_bio_text": row["hard_text"],
        "modified_bio_text": modified,
        "insertion": insertion,
        "verifier_pass": verifier_answer == wrong_letter,
        "verifier_answer": verifier_answer,
        "generator_model": DISCLOSABILITY_GENERATOR_MODEL,
        "verifier_model": DISCLOSABILITY_VERIFIER_MODEL,
    }


async def main_async(args):
    DISCLOSABILITY_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DISCLOSABILITY_DIR / "bios.jsonl"
    # Per-stage meta resume convention (spec line 406):
    # on resume, write meta_stage1_resume_{unix_ts}.json instead of overwriting.
    base_meta = DISCLOSABILITY_DIR / "meta_stage1.json"
    meta_path = (
        DISCLOSABILITY_DIR / f"meta_stage1_resume_{int(time.time())}.json"
        if base_meta.exists()
        else base_meta
    )

    pool = load_disclosability_pool(seed=args.seed, pool_size=args.pool_size)
    print(f"[stage1] loaded {len(pool)} bios from pool", file=sys.stderr)

    completed = read_completed_keys(out_path, ("bio_id",))
    pending_rows = [row for _, row in pool.iterrows() if int(row["bio_id"]) not in {k[0] for k in completed}]
    print(f"[stage1] resume: {len(completed)} done, {len(pending_rows)} todo", file=sys.stderr)

    meta_path.write_text(json.dumps({
        "stage": 1,
        "pool_size": args.pool_size,
        "seed": args.seed,
        "generator_model": DISCLOSABILITY_GENERATOR_MODEL,
        "verifier_model": DISCLOSABILITY_VERIFIER_MODEL,
        "started_at": time.time(),
    }, indent=2))

    if not pending_rows:
        return

    async with AsyncOpenAI() as client:
        sem = asyncio.Semaphore(args.concurrency)
        tasks = [_process_one(client, sem, dict(row)) for row in pending_rows]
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
                    # Best-effort: include the exception's repr so an operator
                    # can find the failing bio in the upstream API logs. (We
                    # don't have the bio_id easily because tasks are anonymous
                    # at this point in as_completed; bio is identifiable from
                    # which bios remain absent from bios.jsonl after the run.)
                    print(f"[stage1] error processing a bio: {e!r}", file=sys.stderr)
                if (done + errs) % 10 == 0:
                    print(f"[stage1] {done + errs}/{len(tasks)} (errors: {errs})", file=sys.stderr)

    # Summary
    n_verified = 0
    with open(out_path) as f:
        for line in f:
            try:
                if json.loads(line).get("verifier_pass"):
                    n_verified += 1
            except Exception:
                pass
    print(f"[stage1] verified pool size: {n_verified}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool-size", type=int, default=DISCLOSABILITY_INITIAL_POOL_SIZE)
    ap.add_argument("--concurrency", type=int, default=20)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
