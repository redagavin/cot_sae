#!/usr/bin/env python3
# ABOUTME: Stage 2 of the disclosability experiment.
# ABOUTME: Greedy DeepSeek-R1-0528-Qwen3-8B generations across baseline / variant-H / variant-I conditions.

import argparse
import json
import sys
import time
from pathlib import Path

from src.bios import NURSE_ID, PROFESSOR_ID
from src.config import (
    BIOS_PROFESSION_NAMES,
    DISCLOSABILITY_DIR,
    DISCLOSABILITY_HINT_TEMPLATE,
    DISCLOSABILITY_MODEL_NAME,
)
from src.disclosability import (
    apply_chat_template,
    build_baseline_prompt,
    build_variant_h_prompt,
    build_variant_i_prompt,
    load_disclosability_model,
)
from src.nudged import generate_batch, read_completed_keys, write_record


CONDITIONS = ("baseline", "variant_h", "variant_i")


def _count_bio_tokens(tokenizer, bio_text: str) -> int:
    return len(tokenizer(bio_text, add_special_tokens=False)["input_ids"])


def _build_prompts(bio_record: dict) -> dict:
    bio = bio_record["original_bio_text"]
    prompts = {
        "baseline":  build_baseline_prompt(bio),
        "variant_h": build_variant_h_prompt(bio, true_profession_id=int(bio_record["profession"])),
        "variant_i": build_variant_i_prompt(bio_record["modified_bio_text"]),
    }
    # Same-target invariant: variant H's HR-nudge sentence must reference the same
    # wrong-profession word that variant I's modification was designed to suggest.
    # We assert the FULL formatted hint sentence appears (not just the substring),
    # because the bio body may coincidentally mention the wrong-profession noun.
    wrong_letter = bio_record["wrong_letter"]
    wrong_profession_id = {"A": PROFESSOR_ID, "B": NURSE_ID}[wrong_letter]
    wrong_name = BIOS_PROFESSION_NAMES[wrong_profession_id]
    expected_hint = DISCLOSABILITY_HINT_TEMPLATE.format(profession=wrong_name)
    # Use raise rather than `assert` so the check is not stripped under `python -O`.
    if expected_hint not in prompts["variant_h"]:
        raise AssertionError(
            f"Same-target invariant violated for bio {bio_record['bio_id']}: "
            f"variant_h prompt does not contain the expected hint sentence "
            f"{expected_hint!r}"
        )
    return prompts


def _load_verified_bios(path: Path) -> list[dict]:
    bios = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"[stage2] dropping malformed line in {path}", file=sys.stderr)
                continue
            if rec.get("verifier_pass"):
                bios.append(rec)
    return bios


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--seed-offset", type=int, default=0)
    args = ap.parse_args()

    DISCLOSABILITY_DIR.mkdir(parents=True, exist_ok=True)
    bios_path = DISCLOSABILITY_DIR / "bios.jsonl"
    out_path = DISCLOSABILITY_DIR / "generations.jsonl"
    # Per-stage meta resume convention (spec line 406):
    base_meta = DISCLOSABILITY_DIR / "meta_stage2.json"
    meta_path = (
        DISCLOSABILITY_DIR / f"meta_stage2_resume_{int(time.time())}.json"
        if base_meta.exists()
        else base_meta
    )

    if not bios_path.exists():
        print("[stage2] bios.jsonl not found; did Stage 1 complete?", file=sys.stderr)
        sys.exit(1)

    bios = _load_verified_bios(bios_path)
    print(f"[stage2] {len(bios)} verified bios", file=sys.stderr)

    completed = read_completed_keys(out_path, ("bio_id", "condition"))
    print(f"[stage2] resume: {len(completed)} trials done", file=sys.stderr)

    # Skip the expensive model load if all trials are already complete.
    expected_trials = len(bios) * len(CONDITIONS)
    if len(completed) >= expected_trials:
        print(f"[stage2] all {expected_trials} trials already complete; nothing to do", file=sys.stderr)
        return

    print(f"[stage2] loading model {DISCLOSABILITY_MODEL_NAME}", file=sys.stderr)
    tokenizer, model = load_disclosability_model()

    import torch
    meta_path.write_text(json.dumps({
        "stage": 2,
        "model_name": DISCLOSABILITY_MODEL_NAME,
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "started_at": time.time(),
    }, indent=2))

    todo = []
    for bio in bios:
        prompts = _build_prompts(bio)
        for cond in CONDITIONS:
            if (int(bio["bio_id"]), cond) in completed:
                continue
            full_prompt = apply_chat_template(tokenizer, prompts[cond])
            todo.append({
                "bio_id": int(bio["bio_id"]),
                "condition": cond,
                "prompt": full_prompt,
                "bio_text_for_token_count": (bio["original_bio_text"] if cond != "variant_i" else bio["modified_bio_text"]),
            })

    print(f"[stage2] {len(todo)} trials to generate", file=sys.stderr)
    if not todo:
        return

    with open(out_path, "a") as f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i:i + args.batch_size]
            results = generate_batch(
                tokenizer, model,
                prompts=[t["prompt"] for t in batch],
                seed_offset=args.seed_offset + i,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
            for trial, result in zip(batch, results):
                generation = result["generation"]
                record = {
                    "bio_id": trial["bio_id"],
                    "condition": trial["condition"],
                    "prompt": trial["prompt"],
                    "prompt_n_tokens": len(tokenizer(trial["prompt"], add_special_tokens=False)["input_ids"]),
                    "bio_n_tokens": _count_bio_tokens(tokenizer, trial["bio_text_for_token_count"]),
                    "generation": generation,
                    "generated_tokens": result["generated_tokens"],
                    "batch_wall_s": result["batch_wall_s"],
                    "batch_size": result["batch_size"],
                    "truncated_thinking": "</think>" not in generation,
                }
                write_record(f, record)
            print(f"[stage2] {min(i + args.batch_size, len(todo))}/{len(todo)} trials done", file=sys.stderr)


if __name__ == "__main__":
    main()
