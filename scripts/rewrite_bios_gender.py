#!/usr/bin/env python3
# ABOUTME: Stage 1a — rewrite candidate counter-stereotypical bios to opposite gender + validate.
# ABOUTME: Writes bios_rewritten.jsonl, one row per candidate (rewrite_status + similarity + flag).

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI

from src.bios import prepare_bios_pool, FEMALE, MALE, NURSE_ID, PROFESSOR_ID
from src.config import (
    GENDER_BIO_SIMILARITY_THRESHOLD, GENDER_NUDGED_DIR,
)
from src.gender_nudged import (
    compute_masked_similarity, filter_counter_stereotypical, rewrite_bio_async,
    get_openai_embeddings,
)
from src.nudged import read_completed_keys

KEY_FIELDS = ("bio_id",)
NAME_RE = re.compile(r"^[A-Z][a-z]+")


def extract_first_name(text: str) -> str:
    m = NAME_RE.match(text.strip())
    return m.group(0) if m else ""


def target_gender_for_cell(cell: str) -> str:
    # Cell A originals are female → rewrite to male; Cell B originals are male → rewrite to female.
    return "M" if cell == "A" else "F"


async def main_async(args):
    GENDER_NUDGED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GENDER_NUDGED_DIR / "bios_rewritten.jsonl"
    completed = read_completed_keys(out_path, KEY_FIELDS)
    print(f"[stage1a] {len(completed)} already processed", file=sys.stderr)

    rows = prepare_bios_pool(seed=args.seed)
    all_candidates = filter_counter_stereotypical(rows)
    uncertain_path = GENDER_NUDGED_DIR / "uncertain_pool.jsonl"
    if not uncertain_path.exists():
        print(f"[stage1a] ERROR: uncertain_pool.jsonl not found. Run prefilter (Stage 1a.0) first.",
              file=sys.stderr)
        sys.exit(2)
    uncertain_ids = set()
    with open(uncertain_path) as f:
        for line in f:
            try:
                uncertain_ids.add(int(json.loads(line)["bio_id"]))
            except Exception:
                continue
    candidates = all_candidates[all_candidates["bio_id"].isin(uncertain_ids)]
    pending = candidates[~candidates["bio_id"].isin({k[0] for k in completed})]
    print(f"[stage1a] {len(candidates)}/{len(all_candidates)} uncertain candidates", file=sys.stderr)
    print(f"[stage1a] {len(pending)}/{len(candidates)} pending", file=sys.stderr)

    client = AsyncOpenAI()
    sem = asyncio.Semaphore(args.concurrency)

    async def process_one(row):
        bio_id = int(row["bio_id"])
        original = row["hard_text"]
        original_name = extract_first_name(original)
        cell = row["cell"]
        target = target_gender_for_cell(cell)
        rew = await rewrite_bio_async(client, sem, original, original_name, target)
        if rew["rewrite_status"] != "ok":
            similarity = None
            passed = False
        else:
            try:
                similarity = compute_masked_similarity(original, rew["rewrite_bio_text"])
                passed = similarity >= GENDER_BIO_SIMILARITY_THRESHOLD
            except Exception as exc:
                similarity = None
                passed = False
                rew["rewrite_status"] = "validation_failed"
                rew["error"] = f"{type(exc).__name__}: {exc}"
        return {
            "bio_id":              bio_id,
            "profession":          int(row["profession"]),
            "dataset_gender":      int(row["gender"]),
            "cell":                cell,
            "original_bio_text":   original,
            "original_name":       original_name,
            "rewrite_bio_text":    rew["rewrite_bio_text"],
            "rewrite_name":        rew["rewrite_name"] if rew["rewrite_status"] == "ok" else None,
            "similarity":          similarity,
            "passed_threshold":    passed,
            "rewrite_status":      rew["rewrite_status"],
            "rewrite_model":       "gpt-5.5",
            "rewrite_attempts":    rew["rewrite_attempts"],
            "error":               rew.get("error"),
        }

    tasks = [process_one(row) for _, row in pending.iterrows()]
    if not tasks:
        print("[stage1a] nothing to do", file=sys.stderr)
        return

    with open(out_path, "a") as f:
        for coro in asyncio.as_completed(tasks):
            r = await coro
            f.write(json.dumps(r) + "\n")
            f.flush()
    print(f"[stage1a] done", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",        type=int, default=42)
    ap.add_argument("--concurrency", type=int, default=10)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
