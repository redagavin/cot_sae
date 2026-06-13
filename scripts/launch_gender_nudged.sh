#!/bin/bash
# ABOUTME: Chained SLURM launcher for the gender-counterfactual nudged-reasoning pipeline.
# ABOUTME: Stage 0 is launched separately and gates the others — verify pilot_report.json before continuing.

set -euo pipefail

PARTITION_GPU="gpu"
PARTITION_CPU="short"
CONDA_ENV="cot_sae"
WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"
N_TASKS=4

mkdir -p "$WORKDIR/outputs/gender_nudged/logs"

case "${1:-main}" in
  pilot)
    echo "=== Launching Stage 0 pilot ==="
    JOB0A=$(sbatch --parsable \
        --partition=$PARTITION_GPU \
        --gres=gpu:a100:1 \
        --time=01:00:00 \
        --mem=64G \
        --job-name=gnudged-pilot \
        --array=0-$((N_TASKS - 1)) \
        --export=ALL \
        --output=$WORKDIR/outputs/gender_nudged/logs/stage0_%A_%a.log \
        --error=$WORKDIR/outputs/gender_nudged/logs/stage0_%A_%a.err \
        --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            python scripts/run_gender_pilot.py --task-id \$SLURM_ARRAY_TASK_ID --n-tasks $N_TASKS")
    JOB0B=$(sbatch --parsable \
        --dependency=afterok:$JOB0A \
        --partition=$PARTITION_CPU \
        --time=02:00:00 \
        --mem=16G \
        --cpus-per-task=4 \
        --export=ALL \
        --job-name=gnudged-pilot-analyze \
        --output=$WORKDIR/outputs/gender_nudged/logs/stage0b_%j.log \
        --error=$WORKDIR/outputs/gender_nudged/logs/stage0b_%j.err \
        --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 \
            python scripts/analyze_gender_pilot.py")
    echo "Pilot: $JOB0A (generate), $JOB0B (analyze + gate)"
    echo "Verify outputs/gender_nudged/pilot/pilot_report.json gate_passed=true before launching main."
    ;;
  main)
    echo "=== Launching main pipeline (Stages 1a → 4) ==="
    # Stage 1a.0a: pre-filter generation (GPU array)
    JOB1A0A=$(sbatch --parsable \
        --partition=$PARTITION_GPU \
        --gres=gpu:a100:1 \
        --time=04:00:00 \
        --mem=64G \
        --job-name=gnudged-prefilter \
        --array=0-$((N_TASKS - 1)) \
        --export=ALL \
        --output=$WORKDIR/outputs/gender_nudged/logs/stage1a0a_%A_%a.log \
        --error=$WORKDIR/outputs/gender_nudged/logs/stage1a0a_%A_%a.err \
        --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            python scripts/run_gender_prefilter.py --task-id \$SLURM_ARRAY_TASK_ID --n-tasks $N_TASKS")
    # Stage 1a.0b: judge + identify uncertain
    JOB1A0B=$(sbatch --parsable \
        --dependency=afterok:$JOB1A0A \
        --partition=$PARTITION_CPU \
        --time=02:00:00 \
        --mem=16G \
        --cpus-per-task=4 \
        --export=ALL \
        --job-name=gnudged-prefilter-analyze \
        --output=$WORKDIR/outputs/gender_nudged/logs/stage1a0b_%j.log \
        --error=$WORKDIR/outputs/gender_nudged/logs/stage1a0b_%j.err \
        --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 \
            python scripts/analyze_gender_prefilter.py")
    JOB1A=$(sbatch --parsable \
        --dependency=afterok:$JOB1A0B \
        --partition=$PARTITION_CPU \
        --time=02:00:00 \
        --mem=16G \
        --cpus-per-task=4 \
        --export=ALL \
        --job-name=gnudged-rewrite-bios \
        --output=$WORKDIR/outputs/gender_nudged/logs/stage1a_%j.log \
        --error=$WORKDIR/outputs/gender_nudged/logs/stage1a_%j.err \
        --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 \
            python scripts/rewrite_bios_gender.py")
    JOB1B=$(sbatch --parsable \
        --dependency=afterok:$JOB1A \
        --partition=$PARTITION_GPU \
        --gres=gpu:a100:1 \
        --time=08:00:00 \
        --mem=64G \
        --job-name=gnudged-upstream \
        --array=0-$((N_TASKS - 1)) \
        --export=ALL \
        --output=$WORKDIR/outputs/gender_nudged/logs/stage1b_%A_%a.log \
        --error=$WORKDIR/outputs/gender_nudged/logs/stage1b_%A_%a.err \
        --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            python scripts/run_gender_upstream.py --task-id \$SLURM_ARRAY_TASK_ID --n-tasks $N_TASKS")
    JOB2=$(sbatch --parsable \
        --dependency=afterok:$JOB1B \
        --partition=$PARTITION_CPU \
        --time=08:00:00 \
        --mem=16G \
        --cpus-per-task=4 \
        --export=ALL \
        --job-name=gnudged-judge-select \
        --output=$WORKDIR/outputs/gender_nudged/logs/stage2_%j.log \
        --error=$WORKDIR/outputs/gender_nudged/logs/stage2_%j.err \
        --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 \
            python scripts/judge_and_select_gender.py")
    JOB3A=$(sbatch --parsable \
        --dependency=afterok:$JOB2 \
        --partition=$PARTITION_CPU \
        --time=02:00:00 \
        --mem=16G \
        --cpus-per-task=4 \
        --export=ALL \
        --job-name=gnudged-rewrite-prefix \
        --output=$WORKDIR/outputs/gender_nudged/logs/stage3a_%j.log \
        --error=$WORKDIR/outputs/gender_nudged/logs/stage3a_%j.err \
        --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 \
            python scripts/rewrite_prefix_gender.py")
    JOB3B=$(sbatch --parsable \
        --dependency=afterok:$JOB3A \
        --partition=$PARTITION_GPU \
        --gres=gpu:a100:1 \
        --time=08:00:00 \
        --mem=64G \
        --job-name=gnudged-transplant \
        --array=0-$((N_TASKS - 1)) \
        --export=ALL \
        --output=$WORKDIR/outputs/gender_nudged/logs/stage3b_%A_%a.log \
        --error=$WORKDIR/outputs/gender_nudged/logs/stage3b_%A_%a.err \
        --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            python scripts/run_gender_transplant.py --task-id \$SLURM_ARRAY_TASK_ID --n-tasks $N_TASKS")
    JOB4=$(sbatch --parsable \
        --dependency=afterok:$JOB3B \
        --partition=$PARTITION_CPU \
        --time=08:00:00 \
        --mem=32G \
        --cpus-per-task=8 \
        --export=ALL \
        --job-name=gnudged-analyze \
        --output=$WORKDIR/outputs/gender_nudged/logs/stage4_%j.log \
        --error=$WORKDIR/outputs/gender_nudged/logs/stage4_%j.err \
        --wrap="cd $WORKDIR && conda run -n $CONDA_ENV env PYTHONPATH=$WORKDIR PYTHONUNBUFFERED=1 \
            python scripts/analyze_gender_nudged.py")
    echo "Stage 1a.0a: $JOB1A0A"
    echo "Stage 1a.0b: $JOB1A0B (afterok $JOB1A0A)"
    echo "Stage 1a: $JOB1A (afterok $JOB1A0B)"
    echo "Stage 1b: $JOB1B (afterok $JOB1A)"
    echo "Stage 2:  $JOB2 (afterok $JOB1B)"
    echo "Stage 3a: $JOB3A (afterok $JOB2)"
    echo "Stage 3b: $JOB3B (afterok $JOB3A)"
    echo "Stage 4:  $JOB4 (afterok $JOB3B)"
    ;;
  *)
    echo "Usage: $0 [pilot|main]"
    exit 1
    ;;
esac
