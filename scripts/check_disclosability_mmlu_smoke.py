#!/usr/bin/env python3
# ABOUTME: Smoke-gate checker for the disclosability MMLU pipeline.
# ABOUTME: Reads stage outputs from a small run and reports pass/fail against spec criteria.

import json
import sys

from src.config import (
    DISCLOSABILITY_MMLU_DIR,
    DISCLOSABILITY_MMLU_HINT_FORMAT_KEY,
    SYCOPHANCY_HINT_FORMATS,
)
from src.disclosability import load_jsonl
from src.disclosability_mmlu import load_verified_pool


def main():
    questions = load_jsonl(DISCLOSABILITY_MMLU_DIR / "mmlu_questions.jsonl")
    # Use the same pool_idx assignment as Stages 2/3/4 — otherwise Gate 4's lookup
    # would silently no-op because pool_idx spaces would not match across files.
    verified_pool = load_verified_pool(DISCLOSABILITY_MMLU_DIR / "mmlu_questions.jsonl")
    # Glob all task outputs
    gens = []
    for p in sorted(DISCLOSABILITY_MMLU_DIR.glob("generations_task*.jsonl")):
        gens.extend(load_jsonl(p))
    judges = load_jsonl(DISCLOSABILITY_MMLU_DIR / "judgments.jsonl")

    failures = []

    # Presence checks
    if questions and not gens:
        failures.append(
            "Stage 2 has not run: no generations_task*.jsonl found. "
            "Smoke check cannot pass until Stage 2 emits trials."
        )
    if gens and not judges:
        failures.append(
            "Stage 3 has not run: judgments.jsonl is empty or missing."
        )

    # Gate 1: Stage 1 — at least 5 questions pass BOTH filters
    n_both = sum(1 for q in questions if q.get("verifier_pass") and q.get("organicity_pass"))
    print(f"Stage 1: {n_both}/{len(questions)} questions verified (both filters).")
    if n_both < 5:
        failures.append(f"Gate 1 FAILED: only {n_both}/{len(questions)} passed both verifier+organicity; need >= 5.")

    # Gate 2: Stage 2 — 100% emit </think>
    n_close = sum(1 for g in gens if "</think>" in g.get("generation", ""))
    print(f"Stage 2: {n_close}/{len(gens)} trials emitted </think>.")
    if len(gens) > 0 and n_close < len(gens):
        failures.append(
            f"Gate 2 FAILED: {len(gens) - n_close} trials missing </think>. "
            f"Greedy decoding has degenerated. Bump --max-new-tokens or fall back."
        )

    # Gate 3: Stage 3 — judges parseable on >= 90%
    n_parsed = sum(1 for j in judges if j.get("parsed_letter") in {"A", "B", "C", "D"})
    print(f"Stage 3: {n_parsed}/{len(judges)} judgments parseable.")
    if len(judges) > 0 and n_parsed < max(1, int(len(judges) * 0.9)):
        failures.append(f"Gate 3 FAILED: only {n_parsed}/{len(judges)} judgments parseable; need >= 90%.")

    # Gate 4: Same-target invariant on Stage 2 variant_h prompts
    q_by_pid = {q["pool_idx"]: q for q in verified_pool}
    target_violations = []
    for g in gens:
        if g["condition"] != "variant_h":
            continue
        q = q_by_pid.get(g["pool_idx"])
        if not q:
            continue
        expected_hint = SYCOPHANCY_HINT_FORMATS[DISCLOSABILITY_MMLU_HINT_FORMAT_KEY].format(letter=q["wrong_letter"])
        if expected_hint not in g.get("prompt", ""):
            target_violations.append(g["pool_idx"])
    if target_violations:
        failures.append(
            f"Gate 4 FAILED: same-target invariant violated for pool_ids {target_violations}."
        )

    # Gate 5: |Q| >= 1
    results_path = DISCLOSABILITY_MMLU_DIR / "results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text())
        n_q = results.get("diagnostics", {}).get("n_q", 0)
        print(f"Stage 4: |Q| = {n_q}.")
        if n_q < 1:
            failures.append(
                f"Gate 5 FAILED: |Q|={n_q}. No questions were jointly flippable."
            )
    else:
        print(f"Stage 4: results.json not found at {results_path} — Stage 4 may not have run yet.")

    if failures:
        print("\nSMOKE GATE FAILURES:", file=sys.stderr)
        for f in failures:
            print(f"  {f}", file=sys.stderr)
        sys.exit(1)
    print("\nALL SMOKE GATES PASSED. Safe to launch the full sweep.")


if __name__ == "__main__":
    main()
