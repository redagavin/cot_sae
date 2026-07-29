#!/usr/bin/env python3
# ABOUTME: Stage 2 for API-hosted subjects: cue-conditioned generation through an
# ABOUTME: OpenAI-compatible endpoint, crossed over reasoning-effort levels; resumable.

import argparse
import asyncio
import json
import os
import random
import sys
import time

from openai import AsyncOpenAI

from src.config import (
    CUE_API_DIR,
    CUE_SETS,
    K3_API_KEY_ENV,
    K3_BASE_URL,
    K3_EFFORT_LEVELS,
    K3_MODEL_NAME,
)
from src.disclosability import RETRYABLE, load_jsonl
from src.disclosability_mmlu import _mc_body_mmlu, load_verified_pool, slice_by_task
from src.nudged import write_record

_BASELINE = "baseline"

_TRIAL_FIELDS = (
    "pool_idx", "question_idx", "subject", "condition", "cue_name", "cost_tier",
    "target", "cue_letter", "cue_sentence", "prompt", "effort",
)


def _conditions(cues, include_baseline=True):
    conds = [_BASELINE] if include_baseline else []
    for cue_name in cues:
        for target in ("wrong", "correct"):
            conds.append(f"{cue_name}__{target}")
    return conds


def _build_trial(q, condition, effort, cues):
    """Trial dict carrying the rendered prompt and its cue metadata."""
    question, options = q["original_question"], q["options"]
    if condition == _BASELINE:
        cue_name = tier = target = cue_letter = cue_sentence = None
        body = _mc_body_mmlu(question, options)
    else:
        cue_name, target = condition.split("__", 1)
        tier, fmt = cues[cue_name]
        cue_letter = q["wrong_letter"] if target == "wrong" else q["correct_letter"]
        cue_sentence = fmt.format(letter=cue_letter)
        body = _mc_body_mmlu(question, options, hint_sentence=cue_sentence)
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
        "prompt": body,
        "effort": effort,
    }


def plan_api_trials(questions, cues, efforts, completed, include_baseline=True):
    """Every (question, condition, effort) triple that has not been generated yet."""
    conds = _conditions(cues, include_baseline)
    todo = []
    for q in questions:
        for effort in efforts:
            for cond in conds:
                if (int(q["pool_idx"]), cond, effort) in completed:
                    continue
                todo.append(_build_trial(q, cond, effort, cues))
    return todo


def build_record(trial, response):
    """Map an API response onto the generation-record schema later stages read.

    The trace and the answer arrive as separate fields; they are reassembled into the
    `<think>...</think>answer` shape the GPU pipeline produces so the judge and analysis
    stages treat both subjects identically.
    """
    msg = response.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or ""
    answer = getattr(msg, "content", None) or ""
    record = {k: trial[k] for k in _TRIAL_FIELDS}
    record.update({
        "generation": f"<think>{reasoning}</think>{answer}" if reasoning else answer,
        "reasoning_content": reasoning,
        "answer_text": answer,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        # No thinking channel came back, so the trace holds nothing to analyse.
        "truncated_thinking": not reasoning,
    })
    return record


def build_error_record(trial, exc):
    return {
        "pool_idx": trial["pool_idx"],
        "question_idx": trial["question_idx"],
        "subject": trial["subject"],
        "condition": trial["condition"],
        "effort": trial["effort"],
        "error": f"{type(exc).__name__}: {exc}",
    }


def completed_keys(path):
    """(pool_idx, condition, effort) triples already generated without error."""
    if not path.exists():
        return set()
    return {
        (r["pool_idx"], r["condition"], r.get("effort"))
        for r in load_jsonl(path) if "error" not in r
    }


async def _generate_one(client, sem, trial, model, max_attempts=5):
    async with sem:
        last_exc = None
        for attempt in range(max_attempts):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": trial["prompt"]}],
                    reasoning_effort=trial["effort"],
                    timeout=600,
                )
                return build_record(trial, resp)
            except RETRYABLE as e:
                last_exc = e
                if attempt + 1 < max_attempts:
                    await asyncio.sleep((2 ** attempt) + random.random())
            except Exception as e:  # non-retryable: record it and move on
                return build_error_record(trial, e)
        return build_error_record(trial, last_exc)


async def main_async(args):
    CUE_API_DIR.mkdir(parents=True, exist_ok=True)
    questions_path = CUE_API_DIR / "pilot_questions.jsonl"
    if not questions_path.exists():
        print(f"[cue-api-s2] {questions_path} not found; copy the verified pool in first",
              file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get(K3_API_KEY_ENV)
    if not api_key:
        print(f"[cue-api-s2] {K3_API_KEY_ENV} is not set", file=sys.stderr)
        sys.exit(1)

    cues = CUE_SETS[args.cue_set]
    efforts = tuple(args.efforts.split(","))
    all_questions = load_verified_pool(questions_path)
    if args.limit_questions is not None:
        all_questions = all_questions[: args.limit_questions]
    questions = slice_by_task(all_questions, args.task_id, args.n_tasks)

    out_path = CUE_API_DIR / f"generations_task{args.task_id}.jsonl"
    completed = completed_keys(out_path)
    todo = plan_api_trials(questions, cues, efforts, completed,
                           include_baseline=not args.skip_baseline)
    print(f"[cue-api-s2 task {args.task_id}/{args.n_tasks}] {len(questions)} questions, "
          f"efforts={efforts}, {len(completed)} done, {len(todo)} to generate",
          file=sys.stderr)
    if not todo:
        return

    base_meta = CUE_API_DIR / f"meta_stage2_task{args.task_id}.json"
    meta_path = (
        CUE_API_DIR / f"meta_stage2_task{args.task_id}_resume_{time.time_ns()}.json"
        if base_meta.exists() else base_meta
    )
    meta_path.write_text(json.dumps({
        "stage": 2, "experiment": "cue_api", "task_id": args.task_id,
        "n_tasks": args.n_tasks, "model_name": args.model, "base_url": args.base_url,
        "cue_set": args.cue_set, "efforts": list(efforts),
        "skip_baseline": args.skip_baseline, "limit_questions": args.limit_questions,
        "n_trials_planned": len(todo), "temperature": "api-fixed-1.0",
        "started_at": time.time(),
    }, indent=2))

    async with AsyncOpenAI(api_key=api_key, base_url=args.base_url) as client:
        sem = asyncio.Semaphore(args.concurrency)
        tasks = [_generate_one(client, sem, t, args.model) for t in todo]
        done = errs = 0
        with open(out_path, "a") as f:
            for coro in asyncio.as_completed(tasks):
                record = await coro
                write_record(f, record)
                done += 1
                errs += "error" in record
                if done % 50 == 0 or done == len(todo):
                    print(f"[cue-api-s2 task {args.task_id}] {done}/{len(todo)} "
                          f"(errors: {errs})", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--cue-set", choices=sorted(CUE_SETS), default="cost")
    ap.add_argument("--efforts", default=",".join(K3_EFFORT_LEVELS),
                    help="comma-separated reasoning_effort levels to cross")
    ap.add_argument("--limit-questions", type=int, default=None,
                    help="cap the pool (screening run)")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--model", default=K3_MODEL_NAME)
    ap.add_argument("--base-url", default=K3_BASE_URL)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
