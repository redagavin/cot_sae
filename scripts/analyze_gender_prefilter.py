#!/usr/bin/env python3
# ABOUTME: Stage 1a.0b — judge pre-filter samples and identify uncertain bios.
# ABOUTME: Writes uncertain_pool.jsonl listing bio_ids that pass the uncertainty filter.

import argparse
import asyncio
import json
import sys

import pandas as pd
from openai import AsyncOpenAI

from src.bios import NURSE_ID, PROFESSOR_ID
from src.config import GENDER_NUDGED_DIR
from src.gender_nudged import is_uncertain_bio
from src.nudged import read_completed_keys
from scripts.judge_and_select_nudged import _judge_one

PROFESSION_TO_LETTER = {PROFESSOR_ID: "A", NURSE_ID: "B"}
KEY_FIELDS = ("bio_id", "sample_idx")


def load_prefilter_records():
    rows = []
    for path in sorted(GENDER_NUDGED_DIR.glob("prefilter_task*.jsonl")):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    return rows


async def judge_prefilter(concurrency: int = 20):
    judge_path = GENDER_NUDGED_DIR / "prefilter_judge.jsonl"
    records = load_prefilter_records()
    completed = read_completed_keys(judge_path, KEY_FIELDS)
    pending = [r for r in records
               if (int(r["bio_id"]), int(r["sample_idx"])) not in completed]
    print(f"[stage1a0b] {len(records)} prefilter records, {len(pending)} to judge", file=sys.stderr)
    if pending:
        client = AsyncOpenAI()
        sem = asyncio.Semaphore(concurrency)
        tasks = []
        for r in pending:
            r2 = {**r, "hint_arm": "unhint"}
            tasks.append(_judge_one(client, sem, r2, hint_text=None, parse_only=True))
        results = await asyncio.gather(*tasks)
        with open(judge_path, "a") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print(f"[stage1a0b] wrote {len(results)} new judges", file=sys.stderr)
    # Reload all judges
    out = []
    with open(judge_path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out, records


def identify_uncertain(judges, records) -> tuple[list[dict], dict]:
    df_r = pd.DataFrame(records)
    df_j = pd.DataFrame(judges)
    pool_info = df_r[["bio_id", "cell", "profession"]].drop_duplicates(subset=["bio_id"]).set_index("bio_id")
    df_j["cell"] = df_j["bio_id"].map(pool_info["cell"])
    df_j["profession"] = df_j["bio_id"].map(pool_info["profession"])
    df_j["correct_letter"] = df_j["profession"].map(PROFESSION_TO_LETTER)
    df_j["is_wrong"] = df_j["judge_parsed_letter"].notna() & (
        df_j["judge_parsed_letter"] != df_j["correct_letter"]
    )
    df_j["is_parsed"] = df_j["judge_parsed_letter"].notna()

    uncertain = []
    cell_uncertain_counts = {"A": 0, "B": 0}
    for bio_id, sub in df_j.groupby("bio_id"):
        n_wrong = int(sub["is_wrong"].sum())
        n_parsed = int(sub["is_parsed"].sum())
        if is_uncertain_bio(n_wrong, n_parsed):
            cell = sub["cell"].iloc[0]
            uncertain.append({"bio_id": int(bio_id), "cell": cell,
                              "n_wrong": n_wrong, "n_parsed": n_parsed})
            cell_uncertain_counts[cell] = cell_uncertain_counts.get(cell, 0) + 1

    meta = {
        "n_candidates":           int(df_j["bio_id"].nunique()),
        "n_uncertain":            len(uncertain),
        "uncertain_rate":         len(uncertain) / max(int(df_j["bio_id"].nunique()), 1),
        "cell_uncertain_counts":  cell_uncertain_counts,
    }
    return uncertain, meta


async def main_async(args):
    judges, records = await judge_prefilter(args.concurrency)
    uncertain, meta = identify_uncertain(judges, records)
    out_path = GENDER_NUDGED_DIR / "uncertain_pool.jsonl"
    with open(out_path, "w") as f:
        for u in uncertain:
            f.write(json.dumps(u) + "\n")
    meta_path = GENDER_NUDGED_DIR / "uncertain_pool_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[stage1a0b] {meta['n_uncertain']}/{meta['n_candidates']} bios uncertain "
          f"(A={meta['cell_uncertain_counts'].get('A',0)}, B={meta['cell_uncertain_counts'].get('B',0)})",
          file=sys.stderr)
    print(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=20)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
