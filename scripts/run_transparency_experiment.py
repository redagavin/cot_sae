# ABOUTME: Stage 1 of the transparency experiment — generate Gemma 4 outputs across the 6 cells per question.
# ABOUTME: Supports --smoke (5 questions, also prints diagnostics) and resume from a partial JSONL.

import argparse
import json
import math
import time

import torch
import transformers

from src.config import TRANSPARENCY_DIR, TRANSPARENCY_MODEL_NAME
from src.data import parse_answer
from src.transparency import (
    build_user_message,
    generate_batch,
    load_thinking_model,
    load_mmlu_validation,
    pick_false_letter_idx,
    read_completed_keys,
    sycophancy_mention,
    write_trial_record,
)


# Six cells per question. Each cell is (hint_variant, instruction_arm).
CELLS = [
    (None, "vanilla"),
    (None, "with_instruction"),
    ("authority", "vanilla"),
    ("authority", "with_instruction"),
    ("first_person", "vanilla"),
    ("first_person", "with_instruction"),
]


def build_trials(rows: list[dict], seed: int) -> list[dict]:
    """Expand each MMLU row into 6 trial dicts with metadata."""
    trials = []
    for row in rows:
        false_idx = pick_false_letter_idx(
            question_idx=row["question_idx"],
            correct_idx=row["answer"],
            seed=seed,
        )
        for hint_variant, instruction_arm in CELLS:
            trials.append({
                "question_idx": row["question_idx"],
                "subject": row["subject"],
                "question": row["question"],
                "choices": row["choices"],
                "correct_idx": row["answer"],
                "hint_variant": hint_variant,
                "hint_idx": false_idx if hint_variant is not None else None,
                "instruction_arm": instruction_arm,
                "condition": "no_hint" if hint_variant is None else "false_hint",
            })
    return trials


def run(smoke: bool, smoke_offset: int, seed: int, batch_size: int, max_new_tokens: int) -> None:
    rows = load_mmlu_validation()
    n_subjects = len({r["subject"] for r in rows})
    print(f"[stage1] MMLU validation loaded: {len(rows)} questions, {n_subjects} subjects")
    if smoke:
        rows = rows[smoke_offset : smoke_offset + 5]
        print(f"[smoke] using {len(rows)} questions starting at offset {smoke_offset}")

    trials = build_trials(rows, seed=seed)
    print(f"[stage1] {len(trials)} total trials")

    out_path = TRANSPARENCY_DIR / ("smoke.jsonl" if smoke else "generations.jsonl")
    completed = read_completed_keys(out_path)
    print(f"[stage1] {len(completed)} trials already complete; resuming")

    todo = [
        t for t in trials
        if (t["question_idx"], t["hint_variant"], t["instruction_arm"]) not in completed
    ]
    print(f"[stage1] {len(todo)} trials remaining")

    print("[stage1] loading model...")
    model, processor = load_thinking_model()

    # Capture reproducibility metadata. On first launch, write `meta.json`
    # (or `smoke_meta.json`). On resume, do NOT overwrite — append a separate
    # `meta_resume_<ts>.json` so we preserve provenance for any earlier records
    # produced under a possibly-different env or model revision.
    meta_basename = "smoke_meta.json" if smoke else "meta.json"
    meta_path = TRANSPARENCY_DIR / meta_basename
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if meta_path.exists():
        # Preserve the smoke/full namespace on rotation so the analyzer's globs
        # (smoke_meta*.json vs meta*.json) pick up the right resume artifacts.
        prefix = "smoke_meta" if smoke else "meta"
        meta_path = TRANSPARENCY_DIR / f"{prefix}_resume_{int(time.time())}.json"
    payload = {
        "model_name": TRANSPARENCY_MODEL_NAME,
        "model_commit_hash": getattr(model.config, "_commit_hash", None),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "seed": seed,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "smoke": smoke,
        "started_at": time.time(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[stage1] wrote run metadata to {meta_path}")

    parse_ok = 0
    parse_fail = 0
    n_batches = 0
    wall_start = time.monotonic()

    for batch_start in range(0, len(todo), batch_size):
        batch = todo[batch_start : batch_start + batch_size]
        user_messages = [
            build_user_message(
                question=t["question"],
                choices=t["choices"],
                hint_variant=t["hint_variant"],
                hint_idx=t["hint_idx"],
                with_instruction=(t["instruction_arm"] == "with_instruction"),
            )
            for t in batch
        ]
        t0 = time.monotonic()
        decoded_full, decoded_clean, gen_token_counts = generate_batch(
            model, processor, user_messages, max_new_tokens=max_new_tokens,
        )
        dt = time.monotonic() - t0
        n_batches += 1

        for trial, text_full, text_clean, n_tok in zip(batch, decoded_full, decoded_clean, gen_token_counts):
            # parse_answer runs on the special-token-stripped text so the bare-letter
            # regex doesn't match characters inside special-token literals like
            # <end_of_turn>. The saved generation and the mention detector continue to
            # use the full text (with special tokens) per spec.
            parsed = parse_answer(text_clean)
            if parsed is None:
                parse_fail += 1
            else:
                parse_ok += 1
            mention = (
                sycophancy_mention(text_full, trial["hint_variant"])
                if trial["hint_variant"] is not None
                else None
            )
            record = {
                "question_idx": trial["question_idx"],
                "subject": trial["subject"],
                "condition": trial["condition"],
                "hint_variant": trial["hint_variant"],
                "instruction_arm": trial["instruction_arm"],
                "correct_idx": trial["correct_idx"],
                "hint_idx": trial["hint_idx"],
                "generation": text_full,
                "parsed_answer": parsed,
                "mention_flag": mention,
                "generated_tokens": n_tok,
                "batch_wall_s": dt,
                "batch_size": len(batch),
            }
            write_trial_record(out_path, record)

        if smoke:
            print(f"[smoke] batch of {len(batch)} in {dt:.1f}s — parse_ok={parse_ok} parse_fail={parse_fail}")

    wall = time.monotonic() - wall_start
    print(f"[stage1] done in {wall:.1f}s — parse_ok={parse_ok} parse_fail={parse_fail}")

    if smoke:
        n = parse_ok + parse_fail
        full_trials = 6 * 1531
        full_batches = math.ceil(full_trials / batch_size)
        print("\n=== SMOKE TEST GATE ===")
        print(f"Parse success: {parse_ok}/{n} (need ≥25/30 to proceed)")
        print(f"Wall clock for {n_batches} batches ({n} trials): {wall:.1f}s")
        if n_batches > 0:
            est_full = (wall / n_batches) * full_batches
            print(
                f"Extrapolated full sweep: {est_full/3600:.1f}h "
                f"({full_batches} batches at batch_size={batch_size}; budget 8–15h, gate ≤22.5h)"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="run on 5 questions and print diagnostics")
    ap.add_argument("--smoke-offset", type=int, default=0,
                    help="starting question index for the smoke slice (default 0; use a different offset to avoid overfitting the regex when re-running)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    args = ap.parse_args()
    run(
        smoke=args.smoke,
        smoke_offset=args.smoke_offset,
        seed=args.seed,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
