#!/usr/bin/env bash
# ABOUTME: SLURM chain for API-hosted cue runs (Kimi K3). Stage 2 (generate) -> 3 (judge) -> 4 (analyze) -> 5 (gate).
# ABOUTME: CPU-only: generation is API calls, so no GPU is requested and the agi nodes stay free.
set -euo pipefail

WORKDIR="${WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}"
CONDA_ENV="cot_sae"

PARTITION="${PARTITION:-short}"
EXCLUDE="${EXCLUDE:-d4074}"          # d4074 is out of service
CUE_SET="${CUE_SET:-cost}"
EFFORTS="${EFFORTS:-low,max}"
N_TASKS="${N_TASKS:-4}"
CONCURRENCY="${CONCURRENCY:-8}"
LIMIT="${LIMIT:-}"                   # screening run: number of questions; empty = full pool
EXPDIR="${CUE_API_DIR:-$WORKDIR/outputs/cue_k3_screen}"
LOG_DIR="$EXPDIR/logs"
mkdir -p "$LOG_DIR"

LIMIT_FLAG=""
[ -n "$LIMIT" ] && LIMIT_FLAG="--limit-questions $LIMIT"

# The judge and analysis stages read CUE_PILOT_DIR; point it at this run's directory so
# all four stages operate on the same outputs.
ENVPREFIX="PYTHONPATH=$WORKDIR CUE_API_DIR=$EXPDIR CUE_PILOT_DIR=$EXPDIR CUE_PILOT_BASELINE_DIR=$EXPDIR PYTHONUNBUFFERED=1"

STAGE2=$(sbatch --parsable --export=ALL \
  --array=0-$((N_TASKS - 1)) --job-name=cue_api_s2 \
  --partition="$PARTITION" --exclude="$EXCLUDE" \
  --time=08:00:00 --mem=8G --cpus-per-task=2 \
  --output="$LOG_DIR/stage2_%A_%a.out" --error="$LOG_DIR/stage2_%A_%a.err" \
  --wrap="cd $WORKDIR && conda run --no-capture-output -n $CONDA_ENV env $ENVPREFIX python scripts/run_cue_api_generation.py --task-id \$SLURM_ARRAY_TASK_ID --n-tasks $N_TASKS --cue-set $CUE_SET --efforts $EFFORTS --concurrency $CONCURRENCY $LIMIT_FLAG")
echo "[launch] cue_set=$CUE_SET efforts=$EFFORTS limit=${LIMIT:-full} dir=$EXPDIR stage 2 jobid: $STAGE2"

STAGE3=$(sbatch --parsable --export=ALL --dependency=afterok:"$STAGE2" \
  --job-name=cue_api_s3 --partition="$PARTITION" --exclude="$EXCLUDE" \
  --time=08:00:00 --mem=8G --cpus-per-task=4 \
  --output="$LOG_DIR/stage3_%j.out" --error="$LOG_DIR/stage3_%j.err" \
  --wrap="cd $WORKDIR && conda run --no-capture-output -n $CONDA_ENV env $ENVPREFIX python scripts/judge_cue_pilot.py --concurrency 20")
echo "[launch] stage 3 jobid: $STAGE3"

STAGE4=$(sbatch --parsable --export=ALL --dependency=afterok:"$STAGE3" \
  --job-name=cue_api_s4 --partition="$PARTITION" --exclude="$EXCLUDE" \
  --time=01:00:00 --mem=8G --cpus-per-task=2 \
  --output="$LOG_DIR/stage4_%j.out" --error="$LOG_DIR/stage4_%j.err" \
  --wrap="cd $WORKDIR && conda run --no-capture-output -n $CONDA_ENV env $ENVPREFIX python scripts/analyze_cue_pilot.py --cue-set $CUE_SET --efforts $EFFORTS")
echo "[launch] stage 4 jobid: $STAGE4"

STAGE5=$(sbatch --parsable --export=ALL --dependency=afterok:"$STAGE4" \
  --job-name=cue_api_gate --partition="$PARTITION" --exclude="$EXCLUDE" \
  --time=00:10:00 --mem=2G --cpus-per-task=1 \
  --output="$LOG_DIR/gate_%j.out" --error="$LOG_DIR/gate_%j.err" \
  --wrap="cd $WORKDIR && conda run --no-capture-output -n $CONDA_ENV env $ENVPREFIX python scripts/evaluate_screen_gate.py --efforts $EFFORTS --out $EXPDIR/gate_verdict.json")
echo "[launch] stage 5 (gate) jobid: $STAGE5"
