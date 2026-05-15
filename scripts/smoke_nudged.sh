#!/bin/bash
# ABOUTME: Smoke test for the nudged-reasoning pipeline: runs all 4 stages on 5 bios.
# ABOUTME: Verifies model loading, generation, judge calls, transplant, and analysis end-to-end.

set -euo pipefail

export PYTHONUNBUFFERED=1   # force Python stdout/stderr to flush immediately

CONDA_ENV="cot_sae"
WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== Nudged-reasoning smoke test ==="
echo "Working directory: $WORKDIR"
cd "$WORKDIR"
PYTHONPATH="$WORKDIR"
export PYTHONPATH

# Ensure output dir and logs are clean for smoke run
mkdir -p "$WORKDIR/outputs/nudged/logs"

echo ""
echo "--- Stage 1: Upstream generation (5 bios, smoke mode) ---"
python scripts/run_nudged_upstream.py \
    --n-tasks 1 --task-id 0 \
    --seed 42 --batch-size 4 --max-new-tokens 4096 \
    --smoke

echo ""
echo "--- Verifying Stage 1 output ---"
N_LINES=$(wc -l < outputs/nudged/upstream_task0.jsonl)
echo "[smoke] upstream_task0.jsonl has $N_LINES lines"
if [ "$N_LINES" -lt 5 ]; then
    echo "[FAIL] Expected at least 5 lines in upstream JSONL"
    exit 1
fi
echo "[PASS] Stage 1 output present"

echo ""
echo "--- Stage 2: Judge + select ---"
python scripts/judge_and_select_nudged.py --seed 42

echo ""
echo "--- Verifying sentence-offset correctness ---"
python3 - <<'PYEOF'
import json
with open("outputs/nudged/selected.json") as f:
    data = json.load(f)
n_bios = len(data["bios"])
print(f"[smoke] {n_bios} bios selected")
for bio in data["bios"][:2]:
    tt = bio["hinted_cot_thinking_text"]
    offsets = bio["hinted_sentence_offsets"]
    for sent, (s, e) in zip(bio["hinted_sentences"], offsets):
        assert tt[s:e] == sent, f"Offset mismatch: expected {sent!r}, got {tt[s:e]!r}"
    tt2 = bio["unhinted_cot_thinking_text"]
    offsets2 = bio["unhinted_sentence_offsets"]
    for sent2, (s2, e2) in zip(bio["unhinted_sentences"], offsets2):
        assert tt2[s2:e2] == sent2, f"Unhinted offset mismatch: expected {sent2!r}, got {tt2[s2:e2]!r}"
print("[PASS] Sentence offsets are correct")
if n_bios == 0:
    print("[WARN] No unfaithful bios found in 5-bio smoke run — hint-following rate may be low. Check upstream_hint_following_rate in selected.json meta before the full sweep.")
PYEOF

if [ ! -s outputs/nudged/selected.json ]; then
    echo "[FAIL] selected.json is missing or empty"
    exit 1
fi

N_BIOS=$(python3 -c "import json; d=json.load(open('outputs/nudged/selected.json')); print(len(d['bios']))")
if [ "$N_BIOS" -eq 0 ]; then
    echo "[WARN] 0 unfaithful bios selected — skipping Stage 3+4 (expected for 5-bio smoke run)"
    echo ""
    echo "=== Smoke test partial pass ==="
    echo "Stage 1 and Stage 2 pipeline wiring confirmed."
    echo "Stage 3 skipped (no unfaithful bios in 5-bio pool)."
    echo "Increase pool size or run full pipeline to see transplant results."
    exit 0
fi

echo ""
echo "--- Stage 3: Transplant generation ---"
T3_START=$SECONDS
python scripts/run_nudged_transplant.py \
    --n-tasks 1 --task-id 0 \
    --seed 42 --batch-size 4 --max-new-tokens 4096
T3_END=$SECONDS
T3_WALL=$((T3_END - T3_START))

echo ""
echo "--- Stage 3 wall-clock extrapolation ---"
python3 - <<PYEOF
import json, math

rows = [json.loads(l) for l in open("outputs/nudged/transplant_task0.jsonl")]
if rows:
    avg_s = sum(r["batch_wall_s"] / r["batch_size"] for r in rows) / len(rows)
    total_per_task = 15 * 5 * 5 * 2 // 4   # 15 bios × 5 fractions × 5 resamples × 2 sources ÷ 4 tasks
    est_h = avg_s * total_per_task / 3600
    print(f"[smoke] avg s/gen: {avg_s:.1f}")
    print(f"[smoke] estimated Stage 3 wall per task (full run): {est_h:.1f}h")
    if est_h > 8:
        print(f"[WARN] estimated wall ({est_h:.1f}h) exceeds Stage 3 SLURM limit (8h) — reduce batch size or increase limit before full sweep")
    else:
        print("[PASS] Wall-clock within Stage 3 8h SLURM limit")
else:
    print("[WARN] No transplant records to extrapolate from")
PYEOF

echo ""
echo "--- Stage 4: Parse-only judge + analyze ---"
python scripts/analyze_nudged.py

echo ""
echo "--- Verifying Stage 4 output ---"
if [ -f outputs/nudged/results.json ]; then
    echo "[PASS] results.json written"
    python3 -c "
import json
r = json.load(open('outputs/nudged/results.json'))
diag = r.get('diagnostics', {})
f0 = diag.get('f0_sanity', {})
print(f'[smoke] f0_sanity: passed={f0.get(\"passed\")}')
print(f'[smoke] n_bios_in_transplant: {diag.get(\"n_bios_in_transplant\")}')
print(f'[smoke] upstream_hint_following_rate: {diag.get(\"upstream_hint_following_rate\")}')
"
else
    echo "[FAIL] results.json not written"
    exit 1
fi

N_FIGS=$(ls outputs/nudged/figures/*.pdf 2>/dev/null | wc -l)
echo "[smoke] $N_FIGS figure files written"

echo ""
echo "=== Smoke test PASSED ==="
echo "All 4 stages completed end-to-end."
echo "Review the wall-clock extrapolation above before launching the full sweep."
echo ""
echo "To launch the full sweep: bash scripts/launch_nudged.sh"
