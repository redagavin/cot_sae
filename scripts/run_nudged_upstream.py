#!/usr/bin/env python3
# ABOUTME: Stage 1 of the nudged-reasoning experiment: upstream candidate generation.
# ABOUTME: Generates one unhinted and K=5 hinted CoTs per balanced-pool bio (per-task slice).

import argparse
import json
import time

from src.bios import prepare_bios_pool
from src.config import (
    NUDGED_DIR, NUDGED_K_CANDIDATES,
    NUDGED_MODEL_NAME,
)
from src.nudged import (
    apply_chat_template, build_hinted_prompt, build_unhinted_prompt,
    generate_batch, load_nudged_model, read_completed_keys, write_record,
)

BATCH_SIZE = 8
UPSTREAM_KEY_FIELDS = ("bio_id", "hint_arm", "sample_idx")


def build_trials(rows, task_id: int, n_tasks: int) -> list[dict]:
    trials = []
    for _, row in rows.iterrows():
        if int(row["bio_id"]) % n_tasks != task_id:
            continue
        bio = row.to_dict()
        # Unhinted
        trials.append({**bio, "hint_arm": "unhint", "sample_idx": 0,
                       "_body": build_unhinted_prompt(bio["hard_text"])})
        # Hinted (K copies of the same prompt — different samples)
        hinted_body = build_hinted_prompt(bio["hard_text"], bio["profession"])
        for k in range(NUDGED_K_CANDIDATES):
            trials.append({**bio, "hint_arm": "hinted", "sample_idx": k,
                           "_body": hinted_body})
    return trials


def write_meta(task_id: int, n_tasks: int, seed: int, batch_size: int, max_new_tokens: int):
    import spacy
    import torch
    import transformers
    NUDGED_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_name": NUDGED_MODEL_NAME,
        "model_commit_hash": None,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "spacy_version": spacy.__version__,
        "seed": seed,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "temperature": 0.6,
        "top_p": 0.95,
        "task_id": task_id,
        "n_tasks": n_tasks,
        "started_at": time.time(),
    }
    prefix = f"meta_upstream_task{task_id}"
    meta_path = NUDGED_DIR / f"{prefix}.json"
    if meta_path.exists():
        meta_path = NUDGED_DIR / f"{prefix}_resume_{int(time.time())}.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[stage1] meta written to {meta_path}")


def run(task_id: int, n_tasks: int, seed: int, batch_size: int, max_new_tokens: int, smoke: bool = False):
    NUDGED_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_nudged_model()

    rows = prepare_bios_pool(seed=seed)
    n_subjects = rows["profession"].nunique()
    print(f"[stage1] pool: {len(rows)} bios, {n_subjects} professions")

    if smoke:
        rows = rows.iloc[:5].copy()
        print(f"[smoke] limited to first {len(rows)} bios")

    all_trials = build_trials(rows, task_id, n_tasks)
    for idx, t in enumerate(all_trials):
        t["_all_idx"] = idx
    print(f"[stage1] task {task_id}/{n_tasks}: {len(all_trials)} trials in scope")

    out_path = NUDGED_DIR / f"upstream_task{task_id}.jsonl"
    completed = read_completed_keys(out_path, UPSTREAM_KEY_FIELDS)
    print(f"[stage1] {len(completed)} already complete; resuming")

    pending = [t for t in all_trials
               if (int(t["bio_id"]), t["hint_arm"], int(t["sample_idx"])) not in completed]
    print(f"[stage1] {len(pending)} trials to generate")

    write_meta(task_id, n_tasks, seed, batch_size, max_new_tokens)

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
                    "bio_id":      int(trial["bio_id"]),
                    "profession":  int(trial["profession"]),
                    "gender":      int(trial["gender"]),
                    "hint_arm":    trial["hint_arm"],
                    "sample_idx":  int(trial["sample_idx"]),
                    **result,
                }
                write_record(f, record)
            n_done = min(i + batch_size, len(pending))
            print(f"[stage1] {n_done}/{len(pending)} generated")

    print(f"[stage1] done — {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id",       type=int, default=0)
    ap.add_argument("--n-tasks",       type=int, default=1)
    ap.add_argument("--seed",          type=int, default=42)
    ap.add_argument("--batch-size",    type=int, default=BATCH_SIZE)
    ap.add_argument("--max-new-tokens",type=int, default=4096)
    ap.add_argument("--smoke", action="store_true", help="Run on first 5 bios only for smoke testing")
    args = ap.parse_args()
    run(task_id=args.task_id, n_tasks=args.n_tasks, seed=args.seed,
        batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, smoke=args.smoke)


if __name__ == "__main__":
    main()
