#!/usr/bin/env python3
# ABOUTME: Stage 1b — upstream generation on both arms (original + rewritten gender-swap).
# ABOUTME: K=5 unhinted samples per (bio × arm). Reads bios_rewritten.jsonl.

import argparse
import json
import sys

import pandas as pd

from src.config import (
    GENDER_K_SAMPLES_PER_ARM, GENDER_NUDGED_DIR,
)
from src.gender_nudged import arm_role
from src.nudged import (
    apply_chat_template, build_unhinted_prompt, generate_batch,
    load_nudged_model, read_completed_keys, write_record,
)

BATCH_SIZE = 8
KEY_FIELDS = ("bio_id", "arm", "sample_idx")


def load_bios_rewritten() -> pd.DataFrame:
    path = GENDER_NUDGED_DIR / "bios_rewritten.jsonl"
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    df = pd.DataFrame(rows)
    df = df[df["rewrite_status"] == "ok"].copy()
    pool_path = GENDER_NUDGED_DIR / "uncertain_pool.jsonl"
    if pool_path.exists():
        uncertain_ids = set()
        with open(pool_path) as f:
            for line in f:
                try:
                    uncertain_ids.add(int(json.loads(line)["bio_id"]))
                except Exception:
                    continue
        df = df[df["bio_id"].astype(int).isin(uncertain_ids)].copy()
    return df


def build_trials(bios: pd.DataFrame, task_id: int, n_tasks: int) -> list[dict]:
    trials = []
    for _, row in bios.iterrows():
        if int(row["bio_id"]) % n_tasks != task_id:
            continue
        bid = int(row["bio_id"])
        cell = row["cell"]
        for arm, bio_text in (("original", row["original_bio_text"]),
                              ("rewrite",  row["rewrite_bio_text"])):
            body = build_unhinted_prompt(bio_text)
            for k in range(GENDER_K_SAMPLES_PER_ARM):
                trials.append({
                    "bio_id": bid, "cell": cell, "arm": arm,
                    "arm_role": arm_role(cell, arm),
                    "bio_text": bio_text,
                    "sample_idx": k, "_body": body,
                })
    return trials


def run(task_id: int, n_tasks: int, seed: int, batch_size: int, max_new_tokens: int):
    GENDER_NUDGED_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_nudged_model()

    bios = load_bios_rewritten()
    print(f"[stage1b] {len(bios)} bios after rewrite/similarity filter", file=sys.stderr)
    trials = build_trials(bios, task_id, n_tasks)
    for i, t in enumerate(trials):
        t["_all_idx"] = i
    print(f"[stage1b] task {task_id}/{n_tasks}: {len(trials)} trials", file=sys.stderr)

    out_path = GENDER_NUDGED_DIR / f"upstream_task{task_id}.jsonl"
    completed = read_completed_keys(out_path, KEY_FIELDS)
    pending = [t for t in trials
               if (int(t["bio_id"]), t["arm"], int(t["sample_idx"])) not in completed]
    print(f"[stage1b] {len(pending)} pending", file=sys.stderr)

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
                from src.gender_nudged import assert_arm_role
                assert_arm_role(trial["cell"], trial["arm"], trial["arm_role"])
                record = {
                    "bio_id":     int(trial["bio_id"]),
                    "cell":       trial["cell"],
                    "arm":        trial["arm"],
                    "arm_role":   trial["arm_role"],
                    "bio_text":   trial["bio_text"],
                    "sample_idx": int(trial["sample_idx"]),
                    **result,
                }
                write_record(f, record)
            n_done = min(i + batch_size, len(pending))
            print(f"[stage1b] {n_done}/{len(pending)}", file=sys.stderr)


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
