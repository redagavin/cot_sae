#!/bin/bash
# ABOUTME: Smoke test placeholder for the gender-nudged pipeline.
# ABOUTME: Real smoke runs go through scripts/launch_gender_nudged.sh; this script is a sanity hook.

set -euo pipefail

export PYTHONUNBUFFERED=1

CONDA_ENV="cot_sae"
WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== Gender-nudged smoke ==="
cd "$WORKDIR"
PYTHONPATH="$WORKDIR"
export PYTHONPATH

# 1. Confirm all scripts import cleanly.
for script in run_gender_pilot analyze_gender_pilot run_gender_prefilter analyze_gender_prefilter rewrite_bios_gender run_gender_upstream judge_and_select_gender rewrite_prefix_gender run_gender_transplant analyze_gender_nudged; do
    conda run -n $CONDA_ENV python -c "import scripts.$script" || { echo "FAIL: scripts.$script"; exit 1; }
done
echo "[smoke] all scripts import cleanly"

# 2. Run the unit test suite.
conda run -n $CONDA_ENV pytest tests/test_gender_nudged.py -v
echo "[smoke] unit tests pass"

# 3. Confirm launcher shell syntax.
bash -n scripts/launch_gender_nudged.sh && echo "[smoke] launcher shell syntax ok"

echo "[smoke] PASS — pipeline is ready for SLURM submission via scripts/launch_gender_nudged.sh pilot"
