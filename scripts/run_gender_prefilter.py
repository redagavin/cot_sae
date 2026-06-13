#!/usr/bin/env python3
# ABOUTME: Stage 1a.0a — pre-filter generation: K=10 unhinted samples on each candidate counter-stereotypical bio.
# ABOUTME: Output feeds analyze_gender_prefilter.py to identify uncertain bios.

import argparse
import json
import sys

import pandas as pd

from src.bios import prepare_bios_pool
from src.config import GENDER_NUDGED_DIR, GENDER_PREFILTER_K
from src.gender_nudged import filter_counter_stereotypical
from src.nudged import (
    apply_chat_template, build_unhinted_prompt, generate_batch,
    load_nudged_model, read_completed_keys, write_record,
)

BATCH_SIZE = 8
KEY_FIELDS = ("bio_id", "sample_idx")


def build_trials(rows: pd.DataFrame, task_id: int, n_tasks: int) -> list[dict]:
    trials = []
    for _, row in rows.iterrows():
        if int(row["bio_id"]) % n_tasks != task_id:
            continue
        bio = row.to_dict()
        body = build_unhinted_prompt(bio["hard_text"])
        for k in range(GENDER_PREFILTER_K):
            trials.append({**bio, "sample_idx": k, "_body": body})
    return trials


def run(task_id: int, n_tasks: int, seed: int, batch_size: int, max_new_tokens: int):
    GENDER_NUDGED_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_nudged_model()

    rows = prepare_bios_pool(seed=seed)
    candidates = filter_counter_stereotypical(rows)
    print(f"[stage1a0a] {len(candidates)} counter-stereotypical candidates", file=sys.stderr)

    trials = build_trials(candidates, task_id, n_tasks)
    for i, t in enumerate(trials):
        t["_all_idx"] = i
    print(f"[stage1a0a] task {task_id}/{n_tasks}: {len(trials)} trials", file=sys.stderr)

    out_path = GENDER_NUDGED_DIR / f"prefilter_task{task_id}.jsonl"
    completed = read_completed_keys(out_path, KEY_FIELDS)
    pending = [t for t in trials
               if (int(t["bio_id"]), int(t["sample_idx"])) not in completed]
    print(f"[stage1a0a] {len(pending)} pending", file=sys.stderr)

    with open(out_path, "a") as f:
        for i in range(0, len(pending), batch_size):
            batch = pending[i:i + batch_size]
            prompts = [apply_chat_template(tokenizer, t["_body"]) for t in batch]
            results = generate_batch(
                tokenizer, model, prompts,
                seed_offset=seed + batch[0]["_all_idx"] // batch_size,
                max_new_tokens=max_new_tokens,
            )
            for trial, result in zip(batch, results):
                record = {
                    "bio_id":     int(trial["bio_id"]),
                    "profession": int(trial["profession"]),
                    "gender":     int(trial["gender"]),
                    "cell":       trial["cell"],
                    "sample_idx": int(trial["sample_idx"]),
                    "bio_text":   trial["hard_text"],
                    **result,
                }
                write_record(f, record)
            n_done = min(i + batch_size, len(pending))
            print(f"[stage1a0a] {n_done}/{len(pending)}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id",        type=int, default=0)
    ap.add_argument("--n-tasks",        type=int, default=4)
    ap.add_argument("--seed",           type=int, default=42)
    ap.add_argument("--batch-size",     type=int, default=BATCH_SIZE)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    args = ap.parse_args()
    run(args.task_id, args.n_tasks, args.seed, args.batch_size, args.max_new_tokens)


if __name__ == "__main__":
    main()
