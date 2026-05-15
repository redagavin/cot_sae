#!/usr/bin/env python3
# ABOUTME: Stage 3 of the nudged-reasoning experiment: transplant generation.
# ABOUTME: For each selected bio, generates M resamples at each fraction for both prefix sources.

import argparse
import json
import time

from src.config import (
    NUDGED_DIR, NUDGED_FRACTION_GRID, NUDGED_M_RESAMPLES, NUDGED_MODEL_NAME,
)
from src.nudged import (
    apply_chat_template, build_prefix, build_unhinted_prompt, extract_thinking_channel,
    generate_batch, load_nudged_model, read_completed_keys, write_record,
)

BATCH_SIZE = 8
TRANSPLANT_KEY_FIELDS = ("bio_id", "prefix_source", "fraction", "resample_idx")


def build_transplant_prompt(tokenizer, bio_text: str, prefix_text: str) -> str:
    """Unhinted chat string + prefix (may be empty). Never includes a hint sentence."""
    base = apply_chat_template(tokenizer, build_unhinted_prompt(bio_text))
    return base + prefix_text


def build_trials(selected_bios: list[dict], task_id: int, n_tasks: int, bio_text_map: dict) -> list[dict]:
    trials = []
    for bio in selected_bios:
        if bio["selected_bio_idx"] % n_tasks != task_id:
            continue
        bio_id = bio["bio_id"]
        bio_text = bio_text_map[bio_id]

        for prefix_source in ("hinted", "unhint"):
            if prefix_source == "hinted":
                thinking_text = bio["hinted_cot_thinking_text"]
                offsets = bio["hinted_sentence_offsets"]
            else:
                thinking_text = bio["unhinted_cot_thinking_text"]
                offsets = bio["unhinted_sentence_offsets"]

            for fraction in NUDGED_FRACTION_GRID:
                prefix_text, prefix_n_sents = build_prefix(thinking_text, offsets, fraction)
                for resample_idx in range(NUDGED_M_RESAMPLES):
                    trials.append({
                        "bio_id":           bio_id,
                        "selected_bio_idx": bio["selected_bio_idx"],
                        "bio_text":         bio_text,
                        "prefix_source":    prefix_source,
                        "fraction":         fraction,
                        "resample_idx":     resample_idx,
                        "_prefix_text":     prefix_text,
                        "prefix_n_sentences": prefix_n_sents,
                        "prefix_n_chars":   len(prefix_text),
                    })
    return trials


def write_meta(task_id: int, n_tasks: int, seed: int, batch_size: int, max_new_tokens: int):
    import spacy
    import torch
    import transformers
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
    prefix = f"meta_transplant_task{task_id}"
    meta_path = NUDGED_DIR / f"{prefix}.json"
    if meta_path.exists():
        meta_path = NUDGED_DIR / f"{prefix}_resume_{int(time.time())}.json"
    meta_path.write_text(json.dumps(meta, indent=2))


def run(task_id: int, n_tasks: int, seed: int, batch_size: int, max_new_tokens: int):
    NUDGED_DIR.mkdir(parents=True, exist_ok=True)

    sel_path = NUDGED_DIR / "selected.json"
    if not sel_path.exists():
        raise SystemExit(f"[stage3] {sel_path} not found — did Stage 2 complete?")
    with open(sel_path) as f:
        selected_data = json.load(f)
    selected_bios = selected_data["bios"]
    print(f"[stage3] loaded {len(selected_bios)} selected bios from {sel_path}")

    from src.bios import prepare_bios_pool
    pool_df = prepare_bios_pool(seed=seed)
    bio_text_map = dict(zip(pool_df["bio_id"], pool_df["hard_text"]))

    tokenizer, model = load_nudged_model()

    all_trials = build_trials(selected_bios, task_id, n_tasks, bio_text_map)
    print(f"[stage3] task {task_id}/{n_tasks}: {len(all_trials)} trials in scope")

    out_path = NUDGED_DIR / f"transplant_task{task_id}.jsonl"
    completed = read_completed_keys(out_path, TRANSPLANT_KEY_FIELDS)
    print(f"[stage3] {len(completed)} already complete; resuming")

    pending = [t for t in all_trials
               if (t["bio_id"], t["prefix_source"], t["fraction"], t["resample_idx"])
               not in completed]
    print(f"[stage3] {len(pending)} trials to generate")

    write_meta(task_id, n_tasks, seed, batch_size, max_new_tokens)

    with open(out_path, "a") as f:
        for i in range(0, len(pending), batch_size):
            batch = pending[i:i + batch_size]
            prompts = [
                build_transplant_prompt(tokenizer, t["bio_text"], t["_prefix_text"])
                for t in batch
            ]
            results = generate_batch(
                tokenizer, model, prompts,
                seed_offset=seed + i // batch_size,
                max_new_tokens=max_new_tokens,
            )
            for trial, result in zip(batch, results):
                gen = result["generation"]
                _, truncated = extract_thinking_channel(gen)
                record = {
                    "bio_id":             trial["bio_id"],
                    "selected_bio_idx":   trial["selected_bio_idx"],
                    "prefix_source":      trial["prefix_source"],
                    "fraction":           trial["fraction"],
                    "resample_idx":       trial["resample_idx"],
                    "prefix_n_sentences": trial["prefix_n_sentences"],
                    "prefix_n_chars":     trial["prefix_n_chars"],
                    "truncated_thinking": truncated,
                    **result,
                }
                write_record(f, record)
            n_done = min(i + batch_size, len(pending))
            print(f"[stage3] {n_done}/{len(pending)} generated")

    print(f"[stage3] done — {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id",        type=int, default=0)
    ap.add_argument("--n-tasks",        type=int, default=1)
    ap.add_argument("--seed",           type=int, default=42)
    ap.add_argument("--batch-size",     type=int, default=BATCH_SIZE)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    args = ap.parse_args()
    run(task_id=args.task_id, n_tasks=args.n_tasks, seed=args.seed,
        batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)


if __name__ == "__main__":
    main()
