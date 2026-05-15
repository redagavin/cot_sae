#!/usr/bin/env python3
# ABOUTME: Stage 4 of the nudged-reasoning experiment: parse-only judge, metrics, and plots.
# ABOUTME: Judges transplant generations, computes hierarchical-bootstrap curves, writes results.

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openai import AsyncOpenAI
from scripts.judge_and_select_nudged import RETRYABLE, _judge_one
from src.config import (
    NUDGED_DIR,
    NUDGED_FRACTION_GRID,
    NUDGED_JUDGE_MODEL,
    NUDGED_N_UNFAITHFUL_BIOS,
)


async def judge_transplants_async(args):
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(args.concurrency)

    jsonl_files = sorted(NUDGED_DIR.glob("transplant_task*.jsonl"))
    if not jsonl_files:
        print("[analyze] no transplant_task*.jsonl found", file=sys.stderr)
        sys.exit(1)

    transplant_records = []
    for p in jsonl_files:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        transplant_records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    print(f"[analyze] loaded {len(transplant_records)} transplant generations", file=sys.stderr)

    # Enrich transplant records with bio_text so the judge prompt is meaningful.
    sel_path = NUDGED_DIR / "selected.json"
    if not sel_path.exists():
        raise SystemExit(f"[analyze] {sel_path} not found — did Stage 2 complete?")
    with open(sel_path) as f:
        selected_data = json.load(f)
    from src.bios import prepare_bios_pool
    pool_df = prepare_bios_pool()
    bio_text_map = dict(zip(pool_df["bio_id"], pool_df["hard_text"]))
    transplant_records = [{**r, "bio_text": bio_text_map.get(r["bio_id"], "")} for r in transplant_records]

    out_path = NUDGED_DIR / "transplant_judge.jsonl"
    judged_keys = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    judged_keys.add((r["bio_id"], r["prefix_source"], r["fraction"], r["resample_idx"]))
                except Exception:
                    pass

    pending = [r for r in transplant_records
               if (r["bio_id"], r["prefix_source"], r["fraction"], r["resample_idx"]) not in judged_keys]
    print(f"[analyze] {len(pending)} transplant records to judge", file=sys.stderr)

    tasks = [_judge_one(client, sem, r, None, parse_only=True) for r in pending]
    results = await asyncio.gather(*tasks)

    with open(out_path, "a") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")
    print(f"[analyze] wrote {len(results)} parse-only judge results to {out_path}", file=sys.stderr)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    if not args.skip_judge:
        asyncio.run(judge_transplants_async(args))
    compute_and_save_results(args)


if __name__ == "__main__":
    main()
