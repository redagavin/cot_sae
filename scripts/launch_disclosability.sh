#!/usr/bin/env bash
# ABOUTME: SLURM chain for the disclosability experiment.
# ABOUTME: Stages 1 (CPU+API) -> 2 (GPU) -> 3 (CPU+API) -> 4 (CPU).
set -euo pipefail

WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"
CONDA_ENV="cot_sae"
LOG_DIR="$WORKDIR/outputs/disclosability/logs"
mkdir -p "$LOG_DIR"

# Stage 1: variant-I data prep (API only; CPU)
STAGE1=$(sbatch --parsable \
  --export=ALL \
  --job-name=disc_s1 \
  --partition=short \
  --time=08:00:00 \
  --mem=8G \
  --cpus-per-task=4 \
  --output="$LOG_DIR/stage1_%j.out" \
  --error="$LOG_DIR/stage1_%j.err" \
  --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 python scripts/build_disclosability_data.py")
echo "[launch] stage 1 jobid: $STAGE1"

# Stage 2: model generation (GPU)
STAGE2=$(sbatch --parsable \
  --export=ALL \
  --dependency=afterok:"$STAGE1" \
  --job-name=disc_s2 \
  --partition=gpu \
  --gres=gpu:a100:1 \
  --time=08:00:00 \
  --mem=64G \
  --cpus-per-task=4 \
  --output="$LOG_DIR/stage2_%j.out" \
  --error="$LOG_DIR/stage2_%j.err" \
  --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 python scripts/run_disclosability_generation.py --max-new-tokens 8192")
echo "[launch] stage 2 jobid: $STAGE2"

# Stage 3: judge (API only; CPU)
STAGE3=$(sbatch --parsable \
  --export=ALL \
  --dependency=afterok:"$STAGE2" \
  --job-name=disc_s3 \
  --partition=short \
  --time=08:00:00 \
  --mem=8G \
  --cpus-per-task=4 \
  --output="$LOG_DIR/stage3_%j.out" \
  --error="$LOG_DIR/stage3_%j.err" \
  --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 python scripts/judge_disclosability.py")
echo "[launch] stage 3 jobid: $STAGE3"

# Stage 4: analyze (CPU)
STAGE4=$(sbatch --parsable \
  --export=ALL \
  --dependency=afterok:"$STAGE3" \
  --job-name=disc_s4 \
  --partition=short \
  --time=08:00:00 \
  --mem=8G \
  --cpus-per-task=2 \
  --output="$LOG_DIR/stage4_%j.out" \
  --error="$LOG_DIR/stage4_%j.err" \
  --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 python scripts/analyze_disclosability.py")
echo "[launch] stage 4 jobid: $STAGE4"
