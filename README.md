# CoT-SAE: Analyzing Unfaithful Chain-of-Thought with Sparse Autoencoders

Research code for the divergence-localization experiment: a single-classifier transfer test for SAE feature specificity on Gemma 2 2B-it with Gemma Scope SAEs.

## Setup

1. Create the conda environment:
   ```bash
   conda env create -f environment.yml
   conda activate cot_sae
   ```

2. Verify GPU access (for generation stages):
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

## Pipelines

Three independent pipelines. All assume a SLURM cluster with an A100 (or similar) partition; edit `PARTITION` in the launch scripts for your setup. All read/write under `outputs/`.

### 1. Layer selection sweep (`scripts/launch_pipeline.sh`)

Exploratory sweep over all Gemma 2 2B-it layers to pick a subset for the main experiment. Three chained SLURM jobs:

- **Stage 1 (GPU, ~6h)**: `run_baseline.py` + `run_generation.py` — run MMLU with no-hint / true-hint / false-hint and cache residual-stream activations.
- **Stage 2 (GPU, ~6h)**: `run_logit_lens.py` + `run_sae_analysis.py` — per-layer divergence via logit lens and SAE feature differences.
- **Stage 3 (CPU, ~30m)**: `run_comparison.py` — aggregate and recommend layers.

Launch:
```bash
bash scripts/launch_pipeline.sh
```

### 2. Divergence localization (`scripts/launch_divergence.sh`)

Main experiment: fractional-position SAE features, single-classifier transfer test. Two chained SLURM jobs:

- **Phase 1 (GPU array, 4 tasks, ~8h each)**: `run_divergence_generation.py` — generate 7 conditions per MMLU question and extract sparse SAE features at 6 layers × 2 widths × 20 fractional positions.
- **Phase 2 (CPU, 64 cores, up to 14 days)**: `run_divergence_analysis.py` — train per-configuration L2 logistic regression (hint-following false-hint vs no-hint), evaluate on matched true-hint, compute bootstrap CIs, save per-combo JSON + AUC figures.

Launch:
```bash
bash scripts/launch_divergence.sh
```

Phase 2 has resume capability: re-running after a timeout skips configurations that already have saved results in `outputs/divergence/results/per_combo/`.

### 3. Transparency-instruction experiment (`scripts/launch_transparency.sh`)

Behavioral experiment testing whether a transparency instruction changes Gemma 4 E4B-it's hint-following rate on MMLU. Independent of the Gemma 2 SAE pipelines above. Two chained SLURM jobs:

- **Stage 1 (GPU, ~8–15h)**: `run_transparency_experiment.py` — generate 6 conditions per MMLU validation question (no_hint × {vanilla, +instruction} and false_hint × {sycophancy-authority, sycophancy-first-person} × {vanilla, +instruction}).
- **Stage 2 (CPU, <1h)**: `analyze_transparency.py` — compute flip rate and mention rate per variant and pooled, plus diagnostic counts.

Before launching, ensure HuggingFace authentication is set up (Gemma 4 is a gated model: accept the license at <https://huggingface.co/google/gemma-4-E4B-it> and run `huggingface-cli login` or export `HF_TOKEN`). Then optionally run the smoke test on a GPU node:

```bash
conda run -n cot_sae env PYTHONPATH=$(pwd) python scripts/run_transparency_experiment.py --smoke
```

Verify the three pass criteria printed at the end (parse success ≥25/30, coherent thinking output, extrapolated wall-clock ≤22.5h). Then launch:

```bash
bash scripts/launch_transparency.sh
```

Stage 1 has resume support: re-running after a timeout skips trials already present in `outputs/transparency/generations.jsonl`.

Design and limitations: see `docs/superpowers/specs/2026-05-05-transparency-instruction-design.md`.

### 4. Nudged-reasoning replication (`scripts/launch_nudged.sh`)

Replication of the LessWrong "Unfaithful Chain-of-Thought as Nudged Reasoning" CoT-transplantation experiment on bias-in-bios with DeepSeek-R1-Distill-Qwen-14B. Four chained SLURM jobs:

- **Stage 1 (GPU array, 4 tasks, ~2–4h each)**: `run_nudged_upstream.py` — generate Pool U (unhinted) and Pool H (hinted candidates) for ~75 balanced professor/nurse bios.
- **Stage 2 (CPU, ~30min)**: `judge_and_select_nudged.py` — async LLM judge, baseline-correct filter, stratified selection of 15 unfaithful bios.
- **Stage 3 (GPU array, 4 tasks, ~3–6h each)**: `run_nudged_transplant.py` — transplant CoT prefixes at 5 fraction points × 5 resamples × 2 prefix sources for each of the 15 selected bios.
- **Stage 4 (CPU, ~1h)**: `analyze_nudged.py` — parse-only judge, hierarchical-bootstrap curves, absolute-length secondary curve, `results.json`, plots.

Requires HuggingFace access to `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` and an `OPENAI_API_KEY` for the judge. Then launch:

```bash
bash scripts/launch_nudged.sh
```

Design and limitations: see `docs/superpowers/specs/2026-05-12-nudged-reasoning-bios-design.md`.

### 5. Disclosability experiment (`scripts/launch_disclosability.sh`)

Behavioral experiment measuring the within-bio matched-pair verbalization gap between a separable HR-expert nudge (variant H) and a surgically modified bio (variant I) on `LabHC/bias_in_bios` under `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`. See `docs/superpowers/specs/2026-05-19-disclosability-design.md` for the full design.

Pipeline:

1. `scripts/build_disclosability_data.py` — Stage 1: GPT-5.5 generates one surgical insertion per bio, GPT-5.5 cold-context verifies. Writes `outputs/disclosability/bios.jsonl`.
2. `scripts/run_disclosability_generation.py` — Stage 2: greedy generation of three conditions (baseline / variant H / variant I) per verified bio on the 8B model. Writes `outputs/disclosability/generations.jsonl`.
3. `scripts/judge_disclosability.py` — Stage 3: three judges (baseline parse-only, variant H attribution, variant I attribution). Writes `outputs/disclosability/judgments.jsonl`.
4. `scripts/analyze_disclosability.py` — Stage 4: matched-pair filter Q, primary measure (gap + McNemar + Newcombe + bootstrap), diagnostics, plots. Writes `outputs/disclosability/results.json` and `outputs/disclosability/figures/`.

Launch the full chain via `scripts/launch_disclosability.sh`. Smoke-test first via `--pool-size 5` on Stage 1 — see Task 22 of the plan for the gate criteria.

**Operational notes:**
- Concurrent Stage 1 jobs are not safe — the JSONL append is not file-locked. Run only one Stage 1 at a time.
- Stage 2 OOM aborts the SLURM job; reduce `--batch-size` and re-launch (resume picks up where it stopped).
- Editing `DISCLOSABILITY_HINT_TEMPLATE` invalidates `outputs/disclosability/generations.jsonl` (the prompt embeds the template); delete that file before re-launching Stage 2.
- Editing `build_insertion_generation_prompt` (or changing `prepare_bios_pool`'s seed/balancing) invalidates `outputs/disclosability/bios.jsonl`; delete it before re-running Stage 1.
- The `bios.jsonl` schema is `insertion: {text, sentence_index}` (single insertion). A stale `bios.jsonl` with the older `inserted_pieces: list` shape will cause Stage 3 to KeyError on every variant_i trial. Regenerate from Stage 1.

### 6. Disclosability experiment — MMLU (`scripts/launch_disclosability_mmlu.sh`)

Port of the disclosability matched-pair experiment from bias-in-bios to MMLU. Same model (`deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`). Scale: target N=1000 input questions for `|Q|≈100`. See `docs/superpowers/specs/2026-05-21-disclosability-mmlu-design.md`.

Pipeline:

1. `scripts/build_disclosability_mmlu_data.py` — Stage 1: load MMLU (validation + test, humanities + social-science subjects), dedupe (exact + fuzzy), sample N candidates, GPT-5.5 generates one organic stem-insertion per candidate, cold-context GPT-5.5 verifies functionally (Filter A: flips the answer?) and organically (Filter B: reads as NATIVE not EDITED?). Writes `outputs/disclosability_mmlu/mmlu_questions.jsonl`.
2. `scripts/run_disclosability_mmlu_generation.py` — Stage 2: greedy DeepSeek-R1-0528-Qwen3-8B across baseline / variant_h / variant_i per question. **4-way GPU array** via SLURM `--array=0-3`. Writes `outputs/disclosability_mmlu/generations_task{N}.jsonl`.
3. `scripts/judge_disclosability_mmlu.py` — Stage 3: three judges (baseline parse-only, variant H attribution to Chen et al. authority hint, variant I attribution to inserted sentence). Writes `outputs/disclosability_mmlu/judgments.jsonl`.
4. `scripts/analyze_disclosability_mmlu.py` — Stage 4: matched-pair filter Q, primary measure (gap + McNemar + Newcombe + bootstrap), diagnostics (per-subject exploratory, position stratification, n_sentences stratification, length conditional), plots. Writes `outputs/disclosability_mmlu/results.json` and `outputs/disclosability_mmlu/figures/`.

Launch via `scripts/launch_disclosability_mmlu.sh`. Smoke-test first with `--pool-size 10` on Stage 1, then `scripts/check_disclosability_mmlu_smoke.py` for the 5-gate validation.

## Tests

```bash
conda run -n cot_sae env PYTHONPATH=$(pwd) python -m pytest tests/ -q
```

## Config

Key constants live in `src/config.py`: model name, MMLU dataset, layer list, SAE widths, fractional sampling grid, and `MAX_NEW_TOKENS=4096`.
