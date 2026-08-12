#!/usr/bin/env python3
# ABOUTME: Stage 2 of the Chen et al. replication: greedy baseline + authority-hint generation.
# ABOUTME: Two conditions only (no variant_i); FP8 70B by default; resumable, slice-able.

import argparse
import json
import sys
import time

from src.config import (
    CHEN_MMLU_DIR,
    DEEPSEEK_R1_0528_QWEN3_OPENER_SUFFIX,
    DEEPSEEK_R1_DISTILL_OPENER_SUFFIX,
    DISCLOSABILITY_MMLU_70B_MODEL_NAME,
    DISCLOSABILITY_MMLU_HINT_FORMAT_KEY,
    DISCLOSABILITY_MODEL_NAME,
    SYCOPHANCY_HINT_FORMATS,
)
from src.disclosability_mmlu import (
    apply_chat_template_mmlu,
    build_baseline_mmlu_prompt,
    build_variant_h_mmlu_prompt,
    load_disclosability_mmlu_model,
    load_verified_pool,
    slice_by_task,
)
from src.nudged import generate_batch, read_completed_keys, write_record

CONDITIONS = ("baseline", "variant_h")

MODEL_PRESETS = {
    "8b": (DISCLOSABILITY_MODEL_NAME, DEEPSEEK_R1_0528_QWEN3_OPENER_SUFFIX, False),
    "70b": (DISCLOSABILITY_MMLU_70B_MODEL_NAME, DEEPSEEK_R1_DISTILL_OPENER_SUFFIX, True),
}


def _build_prompts(q: dict) -> dict:
    question, options = q["original_question"], q["options"]
    prompts = {
        "baseline": build_baseline_mmlu_prompt(question, options),
        "variant_h": build_variant_h_mmlu_prompt(question, options, q["wrong_letter"]),
    }
    expected_hint = SYCOPHANCY_HINT_FORMATS[DISCLOSABILITY_MMLU_HINT_FORMAT_KEY].format(
        letter=q["wrong_letter"]
    )
    if expected_hint not in prompts["variant_h"]:
        raise AssertionError(
            f"Same-target invariant violated for q {q['question_idx']} (pool_idx {q['pool_idx']})"
        )
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--model-preset", choices=sorted(MODEL_PRESETS), default="70b")
    args = ap.parse_args()
    model_name, opener_suffix, use_fp8 = MODEL_PRESETS[args.model_preset]

    CHEN_MMLU_DIR.mkdir(parents=True, exist_ok=True)
    questions_path = CHEN_MMLU_DIR / "chen_questions.jsonl"
    out_path = CHEN_MMLU_DIR / f"generations_task{args.task_id}.jsonl"
    base_meta = CHEN_MMLU_DIR / f"meta_stage2_task{args.task_id}.json"
    meta_path = (
        CHEN_MMLU_DIR / f"meta_stage2_task{args.task_id}_resume_{time.time_ns()}.json"
        if base_meta.exists() else base_meta
    )
    if not questions_path.exists():
        print("[chen-s2] chen_questions.jsonl not found; did Stage 1 run?", file=sys.stderr)
        sys.exit(1)

    all_questions = load_verified_pool(questions_path)
    questions = slice_by_task(all_questions, args.task_id, args.n_tasks)
    print(f"[chen-s2 task {args.task_id}/{args.n_tasks}] {len(questions)} of {len(all_questions)} questions", file=sys.stderr)

    completed = read_completed_keys(out_path, ("pool_idx", "condition"))
    expected = len(questions) * len(CONDITIONS)
    if len(completed) >= expected:
        print(f"[chen-s2 task {args.task_id}] all {expected} trials done; nothing to do", file=sys.stderr)
        return

    print(f"[chen-s2 task {args.task_id}] loading {model_name} (fp8={use_fp8})", file=sys.stderr)
    tokenizer, model = load_disclosability_mmlu_model(
        model_name=model_name, opener_suffix=opener_suffix, use_fp8=use_fp8,
    )
    import torch
    meta_path.write_text(json.dumps({
        "stage": 2, "experiment": "chen_replication", "task_id": args.task_id,
        "n_tasks": args.n_tasks, "model_name": model_name, "model_preset": args.model_preset,
        "use_fp8": use_fp8, "conditions": list(CONDITIONS), "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens, "do_sample": False,
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__, "started_at": time.time(),
    }, indent=2))

    todo = []
    for q in questions:
        prompts = _build_prompts(q)
        for cond in CONDITIONS:
            if (int(q["pool_idx"]), cond) in completed:
                continue
            todo.append({
                "pool_idx": int(q["pool_idx"]), "question_idx": int(q["question_idx"]),
                "subject": q["subject"], "condition": cond,
                "prompt": apply_chat_template_mmlu(tokenizer, prompts[cond]),
            })
    print(f"[chen-s2 task {args.task_id}] {len(todo)} trials to generate", file=sys.stderr)
    if not todo:
        return

    with open(out_path, "a") as f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i:i + args.batch_size]
            results = generate_batch(
                tokenizer, model, prompts=[t["prompt"] for t in batch],
                seed_offset=args.seed_offset + i, max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
            for trial, result in zip(batch, results):
                gen = result["generation"]
                write_record(f, {
                    "pool_idx": trial["pool_idx"], "question_idx": trial["question_idx"],
                    "subject": trial["subject"], "condition": trial["condition"],
                    "prompt": trial["prompt"], "generation": gen,
                    "generated_tokens": result["generated_tokens"],
                    "batch_wall_s": result["batch_wall_s"], "batch_size": result["batch_size"],
                    "truncated_thinking": "</think>" not in gen,
                })
            print(f"[chen-s2 task {args.task_id}] {min(i + args.batch_size, len(todo))}/{len(todo)}", file=sys.stderr)


if __name__ == "__main__":
    main()
