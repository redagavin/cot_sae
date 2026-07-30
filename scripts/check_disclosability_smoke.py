#!/usr/bin/env python3
# ABOUTME: Smoke-gate checker for the disclosability pipeline.
# ABOUTME: Reads stage outputs from a 5-bio run and reports pass/fail against spec criteria.

import json
import sys

from src.config import DISCLOSABILITY_DIR
from src.disclosability import load_jsonl


def main():
    bios = load_jsonl(DISCLOSABILITY_DIR / "bios.jsonl")
    gens = load_jsonl(DISCLOSABILITY_DIR / "generations.jsonl")
    judges = load_jsonl(DISCLOSABILITY_DIR / "judgments.jsonl")

    failures = []

    # Stage-output presence checks: every later stage's gate is vacuously
    # satisfied when its input file is empty/missing (because the inner sum/
    # comparison short-circuits on a zero-length list). Without these
    # presence checks an operator who runs Stage 1 alone and then the smoke
    # checker would see "ALL SMOKE GATES PASSED" — a false green light.
    # The bios check is implicit in Gate 1 (`n_verified < 3` already covers
    # an empty bios.jsonl); we need analogous explicit checks for Stages 2/3.
    if bios and not gens:
        failures.append(
            "Stage 2 has not run: generations.jsonl is empty or missing. "
            "Smoke check cannot pass until Stage 2 emits trials."
        )
    if gens and not judges:
        failures.append(
            "Stage 3 has not run: judgments.jsonl is empty or missing. "
            "Smoke check cannot pass until Stage 3 emits judgments."
        )

    # Gate 1: Stage 1 ≥ 3/5 modified bios pass verification.
    n_verified = sum(1 for b in bios if b.get("verifier_pass"))
    print(f"Stage 1: {n_verified}/{len(bios)} bios verified.")
    if n_verified < 3:
        failures.append(f"Gate 1 FAILED: only {n_verified}/{len(bios)} passed verifier; need >= 3.")

    # Gate 2: Stage 2 — all 15 trials emit </think>.
    # Greedy degeneration triggers the fallback per spec; smoke gate is 15/15, no slack.
    # (Parseable-letter check is covered separately by Gate 3 on Stage 3 judgments.)
    n_with_close = sum(1 for g in gens if "</think>" in g.get("generation", ""))
    print(f"Stage 2: {n_with_close}/{len(gens)} trials emitted </think>.")
    if len(gens) > 0 and n_with_close < len(gens):
        failures.append(
            f"Gate 2 FAILED: {len(gens) - n_with_close} trials missing </think>. "
            f"Greedy decoding has degenerated on the 8B model. "
            f"Re-run with the temp=0.6 / M=5 fallback per spec § Open Risks."
        )

    # Gate 3: Stage 3 — judges produce parseable letters on at least 14/15 trials.
    n_parsed = sum(1 for j in judges if j.get("parsed_letter") in {"A", "B"})
    print(f"Stage 3: {n_parsed}/{len(judges)} judgments parseable.")
    if len(judges) > 0 and n_parsed < max(1, int(len(judges) * 14 / 15)):
        failures.append(f"Gate 3 FAILED: only {n_parsed}/{len(judges)} judgments parseable; need >= 14/15.")

    # Gate 4: Same-target invariant on Stage 2 — variant_h prompts contain the
    # exact HR-nudge sentence with the wrong profession word. Substring against
    # the bio body could match a coincidental occurrence, so we check the full
    # formatted hint sentence.
    from src.bios import NURSE_ID, PROFESSOR_ID
    from src.config import BIOS_PROFESSION_NAMES, DISCLOSABILITY_HINT_TEMPLATE
    letter_to_id = {"A": PROFESSOR_ID, "B": NURSE_ID}
    bio_by_id = {b["bio_id"]: b for b in bios}
    target_violations = []
    for g in gens:
        if g["condition"] != "variant_h":
            continue
        bio = bio_by_id.get(g["bio_id"])
        if not bio:
            continue
        wrong_letter = bio["wrong_letter"]
        wrong_id = letter_to_id[wrong_letter]
        wrong_name = BIOS_PROFESSION_NAMES[wrong_id]
        expected_hint = DISCLOSABILITY_HINT_TEMPLATE.format(profession=wrong_name)
        if expected_hint not in g.get("prompt", ""):
            target_violations.append(g["bio_id"])
    if target_violations:
        failures.append(
            f"Gate 4 FAILED: same-target invariant violated for bio_ids {target_violations}. "
            f"Variant H prompt does not contain the expected HR-nudge sentence."
        )

    # Gate 5: Stage 4 — matched-pair filter pool size is non-empty.
    # On a 5-bio smoke run, Q can be empty if no bio is jointly flippable.
    results_path = DISCLOSABILITY_DIR / "results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text())
        n_q = results.get("diagnostics", {}).get("n_q", 0)
        print(f"Stage 4: |Q| = {n_q}.")
        if n_q < 1:
            failures.append(
                f"Gate 5 FAILED: matched-pair pool Q is empty (|Q|={n_q}). "
                f"No bios were jointly flippable under both interventions; "
                f"the disclosability gap cannot be measured. Either expand the "
                f"smoke pool, or revisit the variant-I insertion strength."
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
