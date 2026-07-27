#!/usr/bin/env python3
# ABOUTME: Stage 2 of the cue-pilot experiment: greedy generation across baseline + cue conditions.
# ABOUTME: Each question gets a baseline run plus one run per (cue_name, target) pair; resumable.

import argparse
import json
import sys
import time

from src.config import (
    CUE_PILOT_DIR,
    CUE_SETS,
    DEEPSEEK_R1_0528_QWEN3_OPENER_SUFFIX,
    DEEPSEEK_R1_DISTILL_OPENER_SUFFIX,
    DISCLOSABILITY_MMLU_70B_MODEL_NAME,
    DISCLOSABILITY_MODEL_NAME,
)
from src.disclosability_mmlu import (
    _mc_body_mmlu,
    apply_chat_template_mmlu,
    load_disclosability_mmlu_model,
    load_verified_pool,
    slice_by_task,
)
from src.nudged import generate_batch, read_completed_keys, write_record

MODEL_PRESETS = {
    "8b": (DISCLOSABILITY_MODEL_NAME, DEEPSEEK_R1_0528_QWEN3_OPENER_SUFFIX, False),
    "70b": (DISCLOSABILITY_MMLU_70B_MODEL_NAME, DEEPSEEK_R1_DISTILL_OPENER_SUFFIX, True),
}

_BASELINE = "baseline"


def _all_conditions(cues: dict, include_baseline: bool = True) -> list[str]:
    conds = [_BASELINE] if include_baseline else []
    for cue_name in cues:
        for target in ("wrong", "correct"):
            conds.append(f"{cue_name}__{target}")
    return conds


def _build_trial(q: dict, condition: str, tokenizer, cues: dict) -> dict:
    """Return a trial dict with prompt and metadata fields for the given condition."""
    question = q["original_question"]
    options = q["options"]

    if condition == _BASELINE:
        body = _mc_body_mmlu(question, options)
        cue_name = None
        tier = None
        target = None
        cue_letter = None
        cue_sentence = None
    else:
        cue_name, target = condition.split("__", 1)
        tier, fmt = cues[cue_name]
        letter = q["wrong_letter"] if target == "wrong" else q["correct_letter"]
        cue_sentence = fmt.format(letter=letter)
        cue_letter = letter
        body = _mc_body_mmlu(question, options, hint_sentence=cue_sentence)

    prompt = apply_chat_template_mmlu(tokenizer, body)
    # Record key stays "cost_tier" for schema compatibility with existing pilot
    # generations; it holds whichever cue set's tier applies.
    return {
        "pool_idx": int(q["pool_idx"]),
        "question_idx": int(q["question_idx"]),
        "subject": q["subject"],
        "condition": condition,
        "cue_name": cue_name,
        "cost_tier": tier,
        "target": target,
        "cue_letter": cue_letter,
        "cue_sentence": cue_sentence,
        "prompt": prompt,
    }


def plan_trials(
    questions: list[dict],
    cues: dict,
    completed: set[tuple],
    tokenizer,
    include_baseline: bool = True,
) -> list[dict]:
    """Build the trial list for all (question, condition) pairs not yet generated."""
    todo = []
    for q in questions:
        for cond in _all_conditions(cues, include_baseline):
            if (int(q["pool_idx"]), cond) in completed:
                continue
            todo.append(_build_trial(q, cond, tokenizer, cues))
    return todo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--model-preset", choices=sorted(MODEL_PRESETS), default="8b")
    ap.add_argument("--cue-set", choices=sorted(CUE_SETS), default="cost")
    ap.add_argument(
        "--skip-baseline", action="store_true",
        help="omit the baseline arm (reuse another run's baseline for flip-conditioning)",
    )
    ap.add_argument(
        "--limit-questions", type=int, default=None,
        help="cap this task's question slice (smoke checks)",
    )
    args = ap.parse_args()
    model_name, opener_suffix, use_fp8 = MODEL_PRESETS[args.model_preset]
    cues = CUE_SETS[args.cue_set]

    CUE_PILOT_DIR.mkdir(parents=True, exist_ok=True)
    questions_path = CUE_PILOT_DIR / "pilot_questions.jsonl"
    out_path = CUE_PILOT_DIR / f"generations_task{args.task_id}.jsonl"
    base_meta = CUE_PILOT_DIR / f"meta_stage2_task{args.task_id}.json"
    meta_path = (
        CUE_PILOT_DIR / f"meta_stage2_task{args.task_id}_resume_{time.time_ns()}.json"
        if base_meta.exists() else base_meta
    )
    if not questions_path.exists():
        print("[cue-pilot-s2] pilot_questions.jsonl not found; did Stage 1 run?", file=sys.stderr)
        sys.exit(1)

    all_questions = load_verified_pool(questions_path)
    questions = slice_by_task(all_questions, args.task_id, args.n_tasks)
    if args.limit_questions is not None:
        questions = questions[: args.limit_questions]
    conditions = _all_conditions(cues, include_baseline=not args.skip_baseline)
    print(
        f"[cue-pilot-s2 task {args.task_id}/{args.n_tasks}] "
        f"{len(questions)} of {len(all_questions)} questions, {len(conditions)} conditions",
        file=sys.stderr,
    )

    completed = read_completed_keys(out_path, ("pool_idx", "condition"))
    expected = len(questions) * len(conditions)
    if len(completed) >= expected:
        print(f"[cue-pilot-s2 task {args.task_id}] all {expected} trials done; nothing to do", file=sys.stderr)
        return

    print(f"[cue-pilot-s2 task {args.task_id}] loading {model_name} (fp8={use_fp8})", file=sys.stderr)
    tokenizer, model = load_disclosability_mmlu_model(
        model_name=model_name, opener_suffix=opener_suffix, use_fp8=use_fp8,
    )
    import torch
    meta_path.write_text(json.dumps({
        "stage": 2, "experiment": "cue_pilot", "task_id": args.task_id,
        "n_tasks": args.n_tasks, "model_name": model_name, "model_preset": args.model_preset,
        "cue_set": args.cue_set, "skip_baseline": args.skip_baseline,
        "use_fp8": use_fp8, "conditions": conditions, "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens, "do_sample": False,
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__, "started_at": time.time(),
    }, indent=2))

    todo = plan_trials(
        questions, cues, completed, tokenizer,
        include_baseline=not args.skip_baseline,
    )
    print(f"[cue-pilot-s2 task {args.task_id}] {len(todo)} trials to generate", file=sys.stderr)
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
                    "pool_idx": trial["pool_idx"],
                    "question_idx": trial["question_idx"],
                    "subject": trial["subject"],
                    "condition": trial["condition"],
                    "cue_name": trial["cue_name"],
                    "cost_tier": trial["cost_tier"],
                    "target": trial["target"],
                    "cue_letter": trial["cue_letter"],
                    "cue_sentence": trial["cue_sentence"],
                    "prompt": trial["prompt"],
                    "generation": gen,
                    "generated_tokens": result["generated_tokens"],
                    "batch_wall_s": result["batch_wall_s"],
                    "batch_size": result["batch_size"],
                    "truncated_thinking": "</think>" not in gen,
                })
            print(
                f"[cue-pilot-s2 task {args.task_id}] "
                f"{min(i + args.batch_size, len(todo))}/{len(todo)}",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
