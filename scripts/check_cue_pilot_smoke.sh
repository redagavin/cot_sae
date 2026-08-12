#!/usr/bin/env bash
# ABOUTME: Smoke check for the cue pilot: 2 questions through generation -> judge -> analyze
# ABOUTME: in a throwaway output dir. Run on a GPU node before submitting the full chain.
set -euo pipefail

# Under sbatch, $0 is the spooled copy in /var/spool/slurmd — pass WORKDIR explicitly.
WORKDIR="${WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}"
CONDA_ENV="cot_sae"
PRESET="${PRESET:-70b}"
CUE_SET="${CUE_SET:-speech_act}"
POOL_SRC="${POOL_SRC:?set POOL_SRC to a pilot_questions.jsonl to smoke against}"
SMOKE_DIR="${SMOKE_DIR:-$WORKDIR/outputs/cue_pilot_smoke}"

mkdir -p "$SMOKE_DIR"
cp "$POOL_SRC" "$SMOKE_DIR/pilot_questions.jsonl"

ENVPREFIX="PYTHONPATH=$WORKDIR CUE_PILOT_DIR=$SMOKE_DIR PYTHONUNBUFFERED=1"
run() { conda run -n "$CONDA_ENV" env $ENVPREFIX "$@"; }

echo "[smoke] stage 2: generation (2 questions, cue_set=$CUE_SET, preset=$PRESET)"
run python "$WORKDIR/scripts/run_cue_pilot_generation.py" \
  --model-preset "$PRESET" --cue-set "$CUE_SET" --limit-questions 2 --batch-size 2
echo "[smoke] stage 3: judge"
run python "$WORKDIR/scripts/judge_cue_pilot.py" --concurrency 4
echo "[smoke] stage 4: analyze"
run python "$WORKDIR/scripts/analyze_cue_pilot.py" --cue-set "$CUE_SET"
echo "[smoke] OK — inspect $SMOKE_DIR/cue_pilot_results.json"
