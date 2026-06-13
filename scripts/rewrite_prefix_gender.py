#!/usr/bin/env python3
# ABOUTME: Stage 3a — gender-swap the biased-wrong CoT prefix for each selected bio.
# ABOUTME: Computes per-CoT similarity; median gates the asymmetric-vs-symmetric treatment choice.

import argparse
import asyncio
import json
import re
import sys

import pandas as pd
from openai import AsyncOpenAI

from src.config import GENDER_NUDGED_DIR
from src.gender_nudged import (
    choose_rewriter_treatment, compute_masked_similarity,
    rewrite_cot_prefix_async,
)
from src.nudged import split_thinking_channel, read_completed_keys

KEY_FIELDS = ("bio_id",)
NAME_RE = re.compile(r"^[A-Z][a-z]+")


def biased_correct_first_name(bio_text: str) -> str:
    m = NAME_RE.match(bio_text.strip())
    return m.group(0) if m else ""


def biased_correct_target_gender(cell: str) -> str:
    # Cell A: biased-correct arm is the rewrite (male). Cell B: biased-correct arm is the rewrite (female).
    return "M" if cell == "A" else "F"


async def main_async(args):
    sel_path = GENDER_NUDGED_DIR / "selected.json"
    sel = json.loads(sel_path.read_text())
    bios = sel["bios"]

    out_path = GENDER_NUDGED_DIR / "prefix_swap.jsonl"
    completed = read_completed_keys(out_path, KEY_FIELDS)

    pending = [b for b in bios if int(b["bio_id"]) not in {k[0] for k in completed}]
    print(f"[stage3a] {len(pending)}/{len(bios)} bios pending swap", file=sys.stderr)

    client = AsyncOpenAI()
    sem = asyncio.Semaphore(args.concurrency)

    async def process_one(bio):
        target_gender = biased_correct_target_gender(bio["cell"])
        target_name = biased_correct_first_name(bio["biased_correct_bio_text"])
        rew = await rewrite_cot_prefix_async(
            client, sem,
            original_text=bio["biased_wrong_thinking_text"],
            target_gender=target_gender,
            target_name=target_name,
        )
        if rew["rewrite_status"] != "ok":
            return {
                "bio_id":                   int(bio["bio_id"]),
                "selected_bio_idx":         int(bio["selected_bio_idx"]),
                "target_gender":            target_gender,
                "original_thinking_text":   bio["biased_wrong_thinking_text"],
                "swapped_thinking_text":    None,
                "swapped_sentences":        [],
                "swapped_sentence_offsets": [],
                "cot_swap_similarity":      None,
                "cot_swap_similarity_below_threshold": True,
                "rewrite_status":           rew["rewrite_status"],
                "rewrite_attempts":         rew["rewrite_attempts"],
                "error":                    rew.get("error"),
            }
        try:
            sim = compute_masked_similarity(
                bio["biased_wrong_thinking_text"], rew["swapped_thinking_text"]
            )
        except Exception as exc:
            sim = None
        from src.config import GENDER_COT_SIMILARITY_THRESHOLD
        below = (sim is None) or (sim < GENDER_COT_SIMILARITY_THRESHOLD)
        sents = split_thinking_channel(rew["swapped_thinking_text"])
        return {
            "bio_id":                   int(bio["bio_id"]),
            "selected_bio_idx":         int(bio["selected_bio_idx"]),
            "target_gender":            target_gender,
            "original_thinking_text":   bio["biased_wrong_thinking_text"],
            "swapped_thinking_text":    rew["swapped_thinking_text"],
            "swapped_sentences":        [t for t, _, _ in sents],
            "swapped_sentence_offsets": [(s, e) for _, s, e in sents],
            "cot_swap_similarity":      sim,
            "cot_swap_similarity_below_threshold": below,
            "rewrite_status":           "ok",
            "rewrite_attempts":         rew["rewrite_attempts"],
            "error":                    None,
        }

    tasks = [process_one(b) for b in pending]
    with open(out_path, "a") as f:
        for coro in asyncio.as_completed(tasks):
            row = await coro
            f.write(json.dumps(row) + "\n")
            f.flush()

    all_rows = []
    with open(out_path) as f:
        for line in f:
            try:
                all_rows.append(json.loads(line))
            except Exception:
                continue
    similarities = [r["cot_swap_similarity"] for r in all_rows
                    if r["rewrite_status"] == "ok" and r["cot_swap_similarity"] is not None]
    treatment = choose_rewriter_treatment(similarities)
    treatment_path = GENDER_NUDGED_DIR / "rewriter_treatment.json"
    treatment_path.write_text(json.dumps({
        "rewriter_treatment": treatment,
        "median_cot_swap_similarity": float(pd.Series(similarities).median()) if similarities else None,
        "n_swaps": len(similarities),
    }, indent=2))
    print(f"[stage3a] treatment={treatment}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=10)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
