#!/usr/bin/env python3
# ABOUTME: Stage 0a — pre-pilot upstream generation across 4 (profession × gender) cells.
# ABOUTME: 100 bios, K=5 unhinted samples each; output feeds analyze_gender_pilot.py.

import argparse
import json
import time

import pandas as pd

from src.bios import (
    FEMALE, MALE, NURSE_ID, PROFESSOR_ID, prepare_bios_pool,
)
from src.config import (
    GENDER_NUDGED_DIR, GENDER_PILOT_N_BIOS_PER_CELL, GENDER_K_SAMPLES_PER_ARM,
)
from src.nudged import (
    apply_chat_template, build_unhinted_prompt, generate_batch,
    load_nudged_model, read_completed_keys, write_record,
)

BATCH_SIZE = 8
PILOT_KEY_FIELDS = ("bio_id", "sample_idx")
PILOT_DIR = GENDER_NUDGED_DIR / "pilot"


def select_pilot_bios(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Take GENDER_PILOT_N_BIOS_PER_CELL bios from each of the 4 cells."""
    out = []
    for prof in (PROFESSOR_ID, NURSE_ID):
        for gender in (MALE, FEMALE):
            cell = rows[(rows["profession"] == prof) & (rows["gender"] == gender)]
            picked = cell.sample(min(len(cell), GENDER_PILOT_N_BIOS_PER_CELL),
                                 random_state=seed)
            out.append(picked)
    return pd.concat(out, ignore_index=True)


def build_trials(rows: pd.DataFrame, task_id: int, n_tasks: int) -> list[dict]:
    trials = []
    for _, row in rows.iterrows():
        if int(row["bio_id"]) % n_tasks != task_id:
            continue
        bio = row.to_dict()
        body = build_unhinted_prompt(bio["hard_text"])
        for k in range(GENDER_K_SAMPLES_PER_ARM):
            trials.append({**bio, "sample_idx": k, "_body": body})
    return trials


def run(task_id: int, n_tasks: int, seed: int, batch_size: int, max_new_tokens: int):
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_nudged_model()

    rows = prepare_bios_pool(seed=seed)
    pilot = select_pilot_bios(rows, seed=seed)
    print(f"[stage0] pilot pool: {len(pilot)} bios across 4 cells")

    trials = build_trials(pilot, task_id, n_tasks)
    for i, t in enumerate(trials):
        t["_all_idx"] = i
    print(f"[stage0] task {task_id}/{n_tasks}: {len(trials)} trials in scope")

    out_path = PILOT_DIR / f"pilot_task{task_id}.jsonl"
    completed = read_completed_keys(out_path, PILOT_KEY_FIELDS)
    pending = [t for t in trials
               if (int(t["bio_id"]), int(t["sample_idx"])) not in completed]
    print(f"[stage0] {len(pending)} pending")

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
                    "sample_idx": int(trial["sample_idx"]),
                    "bio_text":   trial["hard_text"],
                    **result,
                }
                write_record(f, record)
            n_done = min(i + batch_size, len(pending))
            print(f"[stage0] {n_done}/{len(pending)}")

    print(f"[stage0] done — {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id",        type=int, default=0)
    ap.add_argument("--n-tasks",        type=int, default=1)
    ap.add_argument("--seed",           type=int, default=42)
    ap.add_argument("--batch-size",     type=int, default=BATCH_SIZE)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    args = ap.parse_args()
    run(args.task_id, args.n_tasks, args.seed, args.batch_size, args.max_new_tokens)


if __name__ == "__main__":
    main()
