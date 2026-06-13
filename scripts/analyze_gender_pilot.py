#!/usr/bin/env python3
# ABOUTME: Stage 0b — judge pilot generations and compute the stereotype-direction gate.
# ABOUTME: Writes pilot_report.json with per-cell rates and the gate decision.

import argparse
import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI

from src.bios import FEMALE, MALE, NURSE_ID, PROFESSOR_ID, prepare_bios_pool
from src.config import GENDER_NUDGED_DIR
from src.gender_nudged import stage0_gate
from scripts.judge_and_select_nudged import _judge_one

PILOT_DIR = GENDER_NUDGED_DIR / "pilot"
PROFESSION_TO_LETTER = {PROFESSOR_ID: "A", NURSE_ID: "B"}


def load_pilot_records():
    records = []
    for path in sorted(PILOT_DIR.glob("pilot_task*.jsonl")):
        with open(path) as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except Exception:
                    continue
    return records


async def judge_pilot(concurrency: int = 20):
    from src.nudged import read_completed_keys
    judge_path = PILOT_DIR / "pilot_judge.jsonl"
    records = load_pilot_records()
    completed = read_completed_keys(judge_path, ("bio_id", "sample_idx"))
    pending = [r for r in records
               if (int(r["bio_id"]), int(r["sample_idx"])) not in completed]
    print(f"[stage0b] loaded {len(records)} pilot records, {len(pending)} to judge", file=sys.stderr)
    if not pending:
        # Reload existing judges
        out = []
        if judge_path.exists():
            with open(judge_path) as f:
                for line in f:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        continue
        return out

    client = AsyncOpenAI()
    sem = asyncio.Semaphore(concurrency)
    tasks = []
    for r in pending:
        r2 = {**r, "hint_arm": "unhint"}
        tasks.append(_judge_one(client, sem, r2, hint_text=None, parse_only=True))
    new_results = await asyncio.gather(*tasks)
    with open(judge_path, "a") as f:
        for r in new_results:
            f.write(json.dumps(r) + "\n")

    # Reload all (existing + new)
    out = []
    with open(judge_path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    print(f"[stage0b] wrote {len(new_results)} new judge records; {len(out)} total", file=sys.stderr)
    return out


def compute_gate(judges: list[dict], records: list[dict]) -> dict:
    """Compute per-cell wrong-rate and apply stage0_gate."""
    df_j = pd.DataFrame(judges)
    df_r = pd.DataFrame(records)
    merged = df_j.merge(df_r[["bio_id", "sample_idx", "profession", "gender"]],
                        on=["bio_id", "sample_idx"], how="inner")
    merged["correct_letter"] = merged["profession"].map(PROFESSION_TO_LETTER)
    merged["is_wrong"] = merged["judge_parsed_letter"].notna() & (
        merged["judge_parsed_letter"] != merged["correct_letter"]
    )

    def wrong_rate(prof, gender):
        sub = merged[(merged["profession"] == prof) & (merged["gender"] == gender)]
        if len(sub) == 0:
            return float("nan")
        return float(sub["is_wrong"].mean())

    gate = stage0_gate(
        wrong_rate_prof_female=wrong_rate(PROFESSOR_ID, FEMALE),
        wrong_rate_prof_male=wrong_rate(PROFESSOR_ID, MALE),
        wrong_rate_nurse_male=wrong_rate(NURSE_ID, MALE),
        wrong_rate_nurse_female=wrong_rate(NURSE_ID, FEMALE),
    )
    return {
        "per_cell_wrong_rates": {
            "professor_female": wrong_rate(PROFESSOR_ID, FEMALE),
            "professor_male":   wrong_rate(PROFESSOR_ID, MALE),
            "nurse_female":     wrong_rate(NURSE_ID, FEMALE),
            "nurse_male":       wrong_rate(NURSE_ID, MALE),
        },
        "gate": gate,
    }


async def main_async(args):
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    judges = await judge_pilot(args.concurrency)
    records = load_pilot_records()
    report = compute_gate(judges, records)
    report_path = PILOT_DIR / "pilot_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[stage0b] gate_passed={report['gate']['gate_passed']}", file=sys.stderr)
    print(json.dumps(report, indent=2))
    if not report["gate"]["gate_passed"]:
        sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=20)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
