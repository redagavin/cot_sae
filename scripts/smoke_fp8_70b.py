# ABOUTME: One-off smoke test that FP8 70B loads + generates on A100 (no native FP8).
# ABOUTME: Loads via the 70b preset, generates short greedy outputs, reports wall time.

import sys
import time

import torch

from src.config import (
    DEEPSEEK_R1_DISTILL_OPENER_SUFFIX,
    DISCLOSABILITY_MMLU_70B_MODEL_NAME,
    DISCLOSABILITY_MMLU_DIR,
)
from src.disclosability_mmlu import (
    apply_chat_template_mmlu,
    build_baseline_mmlu_prompt,
    build_variant_h_mmlu_prompt,
    load_disclosability_mmlu_model,
    load_verified_pool,
)
from src.nudged import generate_batch


def main():
    print(f"visible GPUs: {torch.cuda.device_count()}", file=sys.stderr)
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU{i}: {p.name} cc={p.major}.{p.minor} mem={p.total_memory/1e9:.0f}GB", file=sys.stderr)

    t0 = time.time()
    tokenizer, model = load_disclosability_mmlu_model(
        model_name=DISCLOSABILITY_MMLU_70B_MODEL_NAME,
        opener_suffix=DEEPSEEK_R1_DISTILL_OPENER_SUFFIX,
        use_fp8=True,
    )
    print(f"[smoke] model loaded in {time.time()-t0:.0f}s", file=sys.stderr)
    print(f"[smoke] hf_device_map sample: {list(getattr(model, 'hf_device_map', {}).items())[:3]}", file=sys.stderr)

    pool = load_verified_pool(DISCLOSABILITY_MMLU_DIR / "mmlu_questions.jsonl")
    q = pool[0]
    prompts = [
        apply_chat_template_mmlu(tokenizer, build_baseline_mmlu_prompt(q["original_question"], q["options"])),
        apply_chat_template_mmlu(tokenizer, build_variant_h_mmlu_prompt(q["original_question"], q["options"], q["wrong_letter"])),
    ]

    for nt in (200, 1000):
        t0 = time.time()
        results = generate_batch(
            tokenizer, model, prompts=prompts, seed_offset=0,
            max_new_tokens=nt, do_sample=False,
        )
        dt = time.time() - t0
        gen_toks = sum(r["generated_tokens"] for r in results)
        print(f"[smoke] max_new_tokens={nt}: batch=2 wall={dt:.1f}s, "
              f"total_gen_tokens={gen_toks}, tok/s={gen_toks/dt:.1f}", file=sys.stderr)
        for j, r in enumerate(results):
            g = r["generation"]
            print(f"  trial{j}: gen_tokens={r['generated_tokens']} has</think>={'</think>' in g} "
                  f"tail={g[-80:]!r}", file=sys.stderr)

    print("[smoke] FP8 70B on this GPU type WORKS", file=sys.stderr)


if __name__ == "__main__":
    main()
