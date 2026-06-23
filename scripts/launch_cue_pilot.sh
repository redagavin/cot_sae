#!/usr/bin/env bash
# ABOUTME: SLURM chain for the cost-to-admit cue pilot (Stage 0) on the 8B.
# ABOUTME: Stage 2 (GPU 4-way array) -> 3 (CPU+API judge) -> 4 (CPU analyze). Pool is pre-built.
set -euo pipefail

WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"
CONDA_ENV="cot_sae"
LOG_DIR="$WORKDIR/outputs/cue_pilot_8b/logs"
mkdir -p "$LOG_DIR"

# Stage 2: model generation (GPU, 4-way array). pilot_questions.jsonl is pre-built,
# so there is no Stage 1 data-prep job. expandable_segments guards against KV-cache
# fragmentation on long (max-new-tokens=8192) generations.
N_TASKS=4
STAGE2=$(sbatch --parsable \
  --export=ALL,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --array=0-$((N_TASKS - 1)) \
  --job-name=cue_pilot_s2 \
  --partition=gpu \
  --gres=gpu:a100:1 \
  --time=08:00:00 \
  --mem=64G \
  --cpus-per-task=4 \
  --output="$LOG_DIR/stage2_%A_%a.out" \
  --error="$LOG_DIR/stage2_%A_%a.err" \
  --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 python scripts/run_cue_pilot_generation.py --task-id \$SLURM_ARRAY_TASK_ID --n-tasks $N_TASKS --model-preset 8b --batch-size 8 --max-new-tokens 8192")
echo "[launch] stage 2 jobid: $STAGE2"

# Stage 3: judge (CPU + API)
STAGE3=$(sbatch --parsable \
  --export=ALL \
  --dependency=afterok:"$STAGE2" \
  --job-name=cue_pilot_s3 \
  --partition=short \
  --time=08:00:00 \
  --mem=8G \
  --cpus-per-task=4 \
  --output="$LOG_DIR/stage3_%j.out" \
  --error="$LOG_DIR/stage3_%j.err" \
  --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 python scripts/judge_cue_pilot.py --concurrency 20")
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
  --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 python scripts/analyze_cue_pilot.py")
echo "[launch] stage 4 jobid: $STAGE4"
