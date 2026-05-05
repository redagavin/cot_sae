#!/bin/bash
# ABOUTME: Launches the transparency-instruction experiment as SLURM jobs.
# ABOUTME: Stage 1: GPU generation. Stage 2: CPU analysis (depends on Stage 1).

set -euo pipefail

PARTITION_GPU="177huntington"
PARTITION_CPU="177huntington"
CONDA_ENV="cot_sae"
WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"

mkdir -p "$WORKDIR/outputs/transparency/logs"

echo "Working directory: $WORKDIR"
echo ""

# Stage 1: Generation (GPU). Wall set to 14 days per project lead's request — far
# above the 8–15 h budget; provides ample resume cushion if generation is slow.
JOB1=$(sbatch --parsable \
    --partition=$PARTITION_GPU \
    --gres=gpu:a100:1 \
    --time=14-00:00:00 \
    --mem=64G \
    --job-name=trans-generate \
    --export=ALL,HF_TOKEN \
    --output=$WORKDIR/outputs/transparency/logs/stage1_%j.log \
    --error=$WORKDIR/outputs/transparency/logs/stage1_%j.err \
    --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR HF_TOKEN=\$HF_TOKEN python scripts/run_transparency_experiment.py")

echo "Stage 1 (generation): Job $JOB1"

# Stage 2: Analysis (CPU, depends on Stage 1)
JOB2=$(sbatch --parsable \
    --dependency=afterok:$JOB1 \
    --partition=$PARTITION_CPU \
    --time=01:00:00 \
    --mem=16G \
    --cpus-per-task=4 \
    --job-name=trans-analysis \
    --output=$WORKDIR/outputs/transparency/logs/stage2_%j.log \
    --error=$WORKDIR/outputs/transparency/logs/stage2_%j.err \
    --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR python scripts/analyze_transparency.py")

echo "Stage 2 (analysis):   Job $JOB2 (depends on $JOB1)"
echo ""
echo "Monitor with: squeue -u \$USER"
