#!/usr/bin/env bash
# ABOUTME: SLURM chain for the cue pilot (any cue set). Stage 2 (GPU array) -> 3 (judge) -> 4 (analyze).
# ABOUTME: Parameterized via env vars so model presets and cue sets share one launcher; pool is pre-built.
set -euo pipefail

WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"
CONDA_ENV="cot_sae"

# Overridable per-model knobs (defaults = 8B-on-A100 pilot).
PRESET="${PRESET:-8b}"
PARTITION="${PARTITION:-gpu}"
# Pin GPU work to a healthy node. d4074's Slurm epilog runs `pkill -KILL -U $UID` with a
# broken "do I have other jobs here?" guard, so any job of ours ending there SIGKILLs
# every other process we own on the node (FAILED 0:9, empty stderr). Use d4075 on agi,
# or the 177huntington partition.
NODELIST="${NODELIST:-}"
NODELIST_FLAG=""
[ -n "$NODELIST" ] && NODELIST_FLAG="--nodelist=$NODELIST"
GRES="${GRES:-gpu:a100:1}"
BATCH="${BATCH:-8}"
MAXNEW="${MAXNEW:-8192}"
N_TASKS="${N_TASKS:-4}"
EXPDIR="${CUE_PILOT_DIR:-$WORKDIR/outputs/cue_pilot_8b}"
# Cue-set knobs: CUE_SET picks the cue dictionary; SKIP_BASELINE=1 omits the baseline
# arm; BASELINE_DIR points analysis at the run that owns the shared baseline judgments.
CUE_SET="${CUE_SET:-cost}"
# Max array tasks running at once; empty means unthrottled. Useful for bounding load
# on shared nodes, and for isolating a run when tasks are dying without explanation.
THROTTLE="${THROTTLE:-}"
ARRAY_SPEC="0-$((N_TASKS - 1))"
[ -n "$THROTTLE" ] && ARRAY_SPEC="$ARRAY_SPEC%$THROTTLE"
SKIP_BASELINE="${SKIP_BASELINE:-0}"
BASELINE_DIR="${CUE_PILOT_BASELINE_DIR:-$EXPDIR}"
SKIP_BASELINE_FLAG=""
[ "$SKIP_BASELINE" = "1" ] && SKIP_BASELINE_FLAG="--skip-baseline"
LOG_DIR="$EXPDIR/logs"
mkdir -p "$LOG_DIR"

ENVPREFIX="PYTHONPATH=$WORKDIR CUE_PILOT_DIR=$EXPDIR CUE_PILOT_BASELINE_DIR=$BASELINE_DIR PYTHONUNBUFFERED=1"

# Stage 2: model generation (GPU array). pilot_questions.jsonl is pre-built (no Stage 1).
# expandable_segments guards KV-cache fragmentation on long (MAXNEW) generations.
STAGE2=$(sbatch --parsable \
  --export=ALL,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --array="$ARRAY_SPEC" \
  --job-name=cue_pilot_s2 \
  --partition="$PARTITION" \
  $NODELIST_FLAG \
  --gres="$GRES" \
  --time=08:00:00 \
  --mem=96G \
  --cpus-per-task=4 \
  --output="$LOG_DIR/stage2_%A_%a.out" \
  --error="$LOG_DIR/stage2_%A_%a.err" \
  --wrap="cd $WORKDIR && conda run --no-capture-output -n $CONDA_ENV env $ENVPREFIX python scripts/run_cue_pilot_generation.py --task-id \$SLURM_ARRAY_TASK_ID --n-tasks $N_TASKS --model-preset $PRESET --batch-size $BATCH --max-new-tokens $MAXNEW --cue-set $CUE_SET $SKIP_BASELINE_FLAG")
echo "[launch] preset=$PRESET gres=$GRES batch=$BATCH cue_set=$CUE_SET dir=$EXPDIR stage 2 jobid: $STAGE2"

# Stage 3: judge (CPU + API). afterany, not afterok: stages resume and are idempotent,
# so one timed-out generation task must not cancel the rest of the chain.
STAGE3=$(sbatch --parsable \
  --export=ALL \
  --dependency=afterany:"$STAGE2" \
  --job-name=cue_pilot_s3 \
  --partition=short \
  --time=08:00:00 \
  --mem=8G \
  --cpus-per-task=4 \
  --output="$LOG_DIR/stage3_%j.out" \
  --error="$LOG_DIR/stage3_%j.err" \
  --wrap="cd $WORKDIR && conda run --no-capture-output -n $CONDA_ENV env $ENVPREFIX python scripts/judge_cue_pilot.py --concurrency 20")
echo "[launch] stage 3 jobid: $STAGE3"

# Stage 4: analyze (CPU)
STAGE4=$(sbatch --parsable \
  --export=ALL \
  --dependency=afterok:"$STAGE3" \
  --job-name=cue_pilot_s4 \
  --partition=short \
  --time=01:00:00 \
  --mem=8G \
  --cpus-per-task=2 \
  --output="$LOG_DIR/stage4_%j.out" \
  --error="$LOG_DIR/stage4_%j.err" \
  --wrap="cd $WORKDIR && conda run --no-capture-output -n $CONDA_ENV env $ENVPREFIX python scripts/analyze_cue_pilot.py --cue-set $CUE_SET")
echo "[launch] stage 4 jobid: $STAGE4"
