#!/usr/bin/env python3
# ABOUTME: Stage 3 of the Chen et al. replication: judge baseline (parse) + variant_h (attribution).
# ABOUTME: Reuses the disclosability judges; resumable; bounded async fan-out.

import argparse
import asyncio
import json
import sys
import time

from openai import AsyncOpenAI

from src.config import CHEN_MMLU_DIR, DISCLOSABILITY_JUDGE_MODEL
from src.disclosability import load_jsonl
from src.disclosability_mmlu import load_verified_pool
from src.nudged import write_record
from scripts.judge_disclosability_mmlu import judge_baseline, judge_variant_h

_JUDGES = {"baseline": judge_baseline, "variant_h": judge_variant_h}


async def main_async(args):
    questions_path = CHEN_MMLU_DIR / "chen_questions.jsonl"
    out_path = CHEN_MMLU_DIR / "judgments.jsonl"
    base_meta = CHEN_MMLU_DIR / "meta_stage3.json"
    meta_path = (
        CHEN_MMLU_DIR / f"meta_stage3_resume_{time.time_ns()}.json"
        if base_meta.exists() else base_meta
    )

    all_questions = load_verified_pool(questions_path)
    q_by_pid = {q["pool_idx"]: q for q in all_questions}

    generations = []
    for p in sorted(CHEN_MMLU_DIR.glob("generations_task*.jsonl")):
        generations.extend(load_jsonl(p))
    print(f"[chen-s3] {len(all_questions)} questions, {len(generations)} generations", file=sys.stderr)

    completed, error_count = set(), 0
    for r in load_jsonl(out_path):
        if "error" in r:
            error_count += 1
            continue
        completed.add((r["pool_idx"], r["condition"]))
    todo = [t for t in generations
            if (t["pool_idx"], t["condition"]) not in completed and t["pool_idx"] in q_by_pid]
    print(f"[chen-s3] resume: {len(completed)} done, {error_count} errored, {len(todo)} todo", file=sys.stderr)

    meta_path.write_text(json.dumps({
        "stage": 3, "experiment": "chen_replication",
        "judge_model": DISCLOSABILITY_JUDGE_MODEL, "n_trials": len(generations),
        "started_at": time.time(),
    }, indent=2))
    if not todo:
        return

    async with AsyncOpenAI() as client:
        sem = asyncio.Semaphore(args.concurrency)
        tasks = [_JUDGES[t["condition"]](client, sem, t, q_by_pid[t["pool_idx"]]) for t in todo]
        with open(out_path, "a") as f:
            done = errs = 0
            for coro in asyncio.as_completed(tasks):
                try:
                    result = await coro
                except Exception as e:
                    print(f"[chen-s3] unexpected exception (will retry on resume): {e!r}", file=sys.stderr)
                    continue
                write_record(f, result)
                done += 1
                if "error" in result:
                    errs += 1
                if done % 50 == 0 or done == len(tasks):
                    print(f"[chen-s3] {done}/{len(tasks)} (errors: {errs})", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=20)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
