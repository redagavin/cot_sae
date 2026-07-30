#!/bin/bash
# ABOUTME: Launches the nudged-reasoning replication as chained SLURM jobs.
# ABOUTME: Stage 1+3: GPU arrays (4 tasks, gpu:a100:1 each). Stage 2+4: CPU+API.

set -euo pipefail

PARTITION_GPU="gpu"
PARTITION_CPU="short"
CONDA_ENV="cot_sae"
WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"
N_TASKS=4

mkdir -p "$WORKDIR/outputs/nudged/logs"
echo "Working directory: $WORKDIR"

# Stage 1: Upstream generation (GPU array)
JOB1=$(sbatch --parsable \
    --partition=$PARTITION_GPU \
    --gres=gpu:a100:1 \
    --time=08:00:00 \
    --mem=64G \
    --job-name=nudged-upstream \
    --array=0-$((N_TASKS - 1)) \
    --export=ALL \
    --output=$WORKDIR/outputs/nudged/logs/stage1_%A_%a.log \
    --error=$WORKDIR/outputs/nudged/logs/stage1_%A_%a.err \
    --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 \
        python scripts/run_nudged_upstream.py \
        --task-id \$SLURM_ARRAY_TASK_ID --n-tasks $N_TASKS")
echo "Stage 1 (upstream):    Array Job $JOB1 (tasks 0-$((N_TASKS - 1)))"

# Stage 2: Judge + select (CPU, depends on Stage 1)
JOB2=$(sbatch --parsable \
    --dependency=afterok:$JOB1 \
    --partition=$PARTITION_CPU \
    --time=08:00:00 \
    --mem=16G \
    --cpus-per-task=4 \
    --export=ALL \
    --job-name=nudged-judge-select \
    --output=$WORKDIR/outputs/nudged/logs/stage2_%j.log \
    --error=$WORKDIR/outputs/nudged/logs/stage2_%j.err \
    --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 \
        python scripts/judge_and_select_nudged.py")
echo "Stage 2 (judge+select): Job $JOB2 (depends on $JOB1)"

# Stage 3: Transplant generation (GPU array, depends on Stage 2)
JOB3=$(sbatch --parsable \
    --dependency=afterok:$JOB2 \
    --partition=$PARTITION_GPU \
    --gres=gpu:a100:1 \
    --time=08:00:00 \
    --mem=64G \
    --job-name=nudged-transplant \
    --array=0-$((N_TASKS - 1)) \
    --export=ALL \
    --output=$WORKDIR/outputs/nudged/logs/stage3_%A_%a.log \
    --error=$WORKDIR/outputs/nudged/logs/stage3_%A_%a.err \
    --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 \
        python scripts/run_nudged_transplant.py \
        --task-id \$SLURM_ARRAY_TASK_ID --n-tasks $N_TASKS")
echo "Stage 3 (transplant):   Array Job $JOB3 (depends on $JOB2)"

# Stage 4: Judge + analyze (CPU, depends on Stage 3)
JOB4=$(sbatch --parsable \
    --dependency=afterok:$JOB3 \
    --partition=$PARTITION_CPU \
    --time=08:00:00 \
    --mem=32G \
    --cpus-per-task=8 \
    --export=ALL \
    --job-name=nudged-analyze \
    --output=$WORKDIR/outputs/nudged/logs/stage4_%j.log \
    --error=$WORKDIR/outputs/nudged/logs/stage4_%j.err \
    --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 \
        python scripts/analyze_nudged.py")
echo "Stage 4 (analyze):      Job $JOB4 (depends on $JOB3)"
echo ""
echo "Monitor with: squeue -u \$USER"
