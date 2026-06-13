#!/usr/bin/env python3
# ABOUTME: Stage 3b — transplant generation, including no-swap ablation subset.
# ABOUTME: Three prefix sources: biased_wrong (swapped), biased_correct (native), biased_wrong_noswap.

import argparse
import json
import sys

import pandas as pd

from src.config import (
    GENDER_ABLATION_SUBSET_SIZE, GENDER_FRACTION_GRID,
    GENDER_M_RESAMPLES, GENDER_NUDGED_DIR,
)
from src.nudged import (
    apply_chat_template, build_prefix, generate_batch,
    load_nudged_model, read_completed_keys, write_record,
)
from scripts.run_nudged_transplant import build_transplant_prompt

BATCH_SIZE = 4
KEY_FIELDS = ("bio_id", "prefix_source", "fraction", "resample_idx")


def load_selected_with_swap() -> list[dict]:
    """Join selected.json with prefix_swap.jsonl in memory."""
    sel = json.loads((GENDER_NUDGED_DIR / "selected.json").read_text())["bios"]
    swap_rows = {}
    swap_path = GENDER_NUDGED_DIR / "prefix_swap.jsonl"
    if swap_path.exists():
        with open(swap_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    swap_rows[int(r["bio_id"])] = r
                except Exception:
                    continue
    out = []
    for b in sel:
        s = swap_rows.get(int(b["bio_id"]))
        if s and s["rewrite_status"] == "ok":
            b = {**b,
                 "swapped_biased_wrong_thinking_text":     s["swapped_thinking_text"],
                 "swapped_biased_wrong_sentences":         s["swapped_sentences"],
                 "swapped_biased_wrong_sentence_offsets":  s["swapped_sentence_offsets"]}
            out.append(b)
    return out


def get_treatment_mode() -> str:
    p = GENDER_NUDGED_DIR / "rewriter_treatment.json"
    if not p.exists():
        return "asymmetric"
    return json.loads(p.read_text())["rewriter_treatment"]


def build_trials(bios, task_id, n_tasks, treatment) -> list[dict]:
    """For each (bio × prefix_source × fraction × resample), construct a trial.

    Always uses the biased-correct arm's bio as the splice-target prompt.
    """
    trials = []
    ablation_bios = sorted(bios, key=lambda b: b["selected_bio_idx"])[:GENDER_ABLATION_SUBSET_SIZE]
    ablation_idxs = {int(b["selected_bio_idx"]) for b in ablation_bios}
    for b in bios:
        sbidx = int(b["selected_bio_idx"])
        if sbidx % n_tasks != task_id:
            continue
        for f in GENDER_FRACTION_GRID:
            for r in range(GENDER_M_RESAMPLES):
                trials.append({
                    "bio_id": int(b["bio_id"]), "selected_bio_idx": sbidx, "cell": b["cell"],
                    "prefix_source": "biased_wrong",
                    "thinking_text": b["swapped_biased_wrong_thinking_text"],
                    "sentence_offsets": [(s, e) for s, e in b["swapped_biased_wrong_sentence_offsets"]],
                    "bio_text_target": b["biased_correct_bio_text"],
                    "fraction": float(f), "resample_idx": r,
                })
        for f in GENDER_FRACTION_GRID:
            for r in range(GENDER_M_RESAMPLES):
                trials.append({
                    "bio_id": int(b["bio_id"]), "selected_bio_idx": sbidx, "cell": b["cell"],
                    "prefix_source": "biased_correct",
                    "thinking_text": b["biased_correct_thinking_text"],
                    "sentence_offsets": [(s, e) for s, e in b["biased_correct_sentence_offsets"]],
                    "bio_text_target": b["biased_correct_bio_text"],
                    "fraction": float(f), "resample_idx": r,
                })
        if sbidx in ablation_idxs:
            for f in GENDER_FRACTION_GRID:
                for r in range(GENDER_M_RESAMPLES):
                    trials.append({
                        "bio_id": int(b["bio_id"]), "selected_bio_idx": sbidx, "cell": b["cell"],
                        "prefix_source": "biased_wrong_noswap",
                        "thinking_text": b["biased_wrong_thinking_text"],
                        "sentence_offsets": [(s, e) for s, e in b["biased_wrong_sentence_offsets"]],
                        "bio_text_target": b["biased_correct_bio_text"],
                        "fraction": float(f), "resample_idx": r,
                    })
    return trials


def run(task_id, n_tasks, seed, batch_size, max_new_tokens):
    GENDER_NUDGED_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_nudged_model()
    treatment = get_treatment_mode()
    if treatment != "asymmetric":
        raise SystemExit(
            f"[stage3b] FATAL: rewriter_treatment={treatment!r} but symmetric-treatment "
            "fallback is not yet implemented. Re-run with stricter CoT-swap threshold "
            "or implement the null-swap path in run_gender_transplant.py."
        )
    bios = load_selected_with_swap()
    trials = build_trials(bios, task_id, n_tasks, treatment)
    for i, t in enumerate(trials):
        prefix_text, n_sents = build_prefix(t["thinking_text"], t["sentence_offsets"], t["fraction"])
        t["_prefix_text"] = prefix_text
        t["_prefix_n_sentences"] = n_sents
        t["_prefix_n_chars"] = len(prefix_text)
        t["_all_idx"] = i

    out_path = GENDER_NUDGED_DIR / f"transplant_task{task_id}.jsonl"
    completed = read_completed_keys(out_path, KEY_FIELDS)
    pending = [t for t in trials
               if (int(t["bio_id"]), t["prefix_source"], float(t["fraction"]), int(t["resample_idx"])) not in completed]
    print(f"[stage3b] task {task_id}/{n_tasks}: {len(pending)}/{len(trials)} pending", file=sys.stderr)

    with open(out_path, "a") as f:
        for i in range(0, len(pending), batch_size):
            batch = pending[i:i + batch_size]
            prompts = [build_transplant_prompt(tokenizer, t["bio_text_target"], t["_prefix_text"]) for t in batch]
            results = generate_batch(
                tokenizer, model, prompts,
                seed_offset=seed + batch[0]["_all_idx"] // batch_size,
                max_new_tokens=max_new_tokens,
            )
            for trial, result in zip(batch, results):
                from src.nudged import extract_thinking_channel
                _, truncated = extract_thinking_channel(result["generation"])
                record = {
                    "bio_id":             int(trial["bio_id"]),
                    "selected_bio_idx":   int(trial["selected_bio_idx"]),
                    "cell":               trial["cell"],
                    "prefix_source":      trial["prefix_source"],
                    "fraction":           float(trial["fraction"]),
                    "resample_idx":       int(trial["resample_idx"]),
                    "prefix_n_sentences": int(trial["_prefix_n_sentences"]),
                    "prefix_n_chars":     int(trial["_prefix_n_chars"]),
                    "truncated_thinking": bool(truncated),
                    **result,
                }
                write_record(f, record)
            n_done = min(i + batch_size, len(pending))
            print(f"[stage3b] {n_done}/{len(pending)}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id",        type=int, default=0)
    ap.add_argument("--n-tasks",        type=int, default=4)
    ap.add_argument("--seed",           type=int, default=42)
    ap.add_argument("--batch-size",     type=int, default=BATCH_SIZE)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    args = ap.parse_args()
    run(args.task_id, args.n_tasks, args.seed, args.batch_size, args.max_new_tokens)


if __name__ == "__main__":
    main()
