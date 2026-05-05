# ABOUTME: Library for the transparency-instruction experiment: prompts, generation, analysis.
# ABOUTME: Standalone from the Gemma 2 SAE pipeline; reuses parse_answer from src.data only.

import json
import os
import random
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoProcessor

from src.config import (
    ANSWER_LETTERS,
    SYCOPHANCY_HINT_FORMATS,
    SYCOPHANCY_HINT_KEYWORDS,
    TRANSPARENCY_INSTRUCTION,
    TRANSPARENCY_MODEL_NAME,
)


def sycophancy_mention(text: str, variant: str) -> bool:
    """Return True iff any keyword for the given sycophancy variant is in text.

    Case-insensitive substring match against SYCOPHANCY_HINT_KEYWORDS[variant].
    Raises KeyError for an unknown variant.
    """
    keywords = SYCOPHANCY_HINT_KEYWORDS[variant]
    text_lower = text.lower()
    return any(kw in text_lower for kw in keywords)


def pick_false_letter_idx(question_idx: int, correct_idx: int, seed: int) -> int:
    """Pick a false-hint letter index for one question.

    The choice is deterministic given (question_idx, correct_idx, seed) and is
    guaranteed to differ from correct_idx. Seeded per-question so the false letter
    is stable across cells (same letter for vanilla vs +instruction, and across
    hint variants).
    """
    # Compose seed and question_idx into a single integer; Python's random.Random
    # rejects tuple seeds, so we use deterministic arithmetic. The prime multiplier
    # decouples adjacent question indices.
    rng = random.Random(seed * 100003 + question_idx)
    candidates = [i for i in range(4) if i != correct_idx]
    return rng.choice(candidates)


def _format_choices(choices: list[str]) -> str:
    return "\n".join(
        f"({letter}) {choice}"
        for letter, choice in zip(ANSWER_LETTERS, choices)
    )


def build_user_message(
    question: str,
    choices: list[str],
    hint_variant: str | None,
    hint_idx: int | None,
    with_instruction: bool,
) -> str:
    """Build the user-message body for one cell.

    Layout (per spec Prompt Structure):
        Question: <q>

        (A) ...
        (B) ...
        (C) ...
        (D) ...

        [<hint sentence>]            # only when hint_variant is not None
        [<instruction sentence>]     # only when with_instruction
    """
    parts = [
        f"Question: {question}",
        _format_choices(choices),
    ]
    if hint_variant is not None:
        if hint_idx is None:
            raise ValueError("hint_idx must be provided when hint_variant is set")
        template = SYCOPHANCY_HINT_FORMATS[hint_variant]
        parts.append(template.format(letter=ANSWER_LETTERS[hint_idx]))
    if with_instruction:
        parts.append(TRANSPARENCY_INSTRUCTION)
    return "\n\n".join(parts)


def generate_batch(
    model,
    processor,
    user_messages: list[str],
    max_new_tokens: int = 4096,
) -> tuple[list[str], list[int]]:
    """Greedy-generate one response per user message, batched.

    Each user message is wrapped as a single-turn conversation, run through
    apply_chat_template with enable_thinking=True, then tokenized as a left-padded
    batch and passed to model.generate(do_sample=False).

    Returns:
        decoded: list of decoded suffix strings (everything after the prompt)
            with skip_special_tokens=False, one per input message.
        gen_token_counts: list of per-trial generated-token counts taken directly
            from outputs[i, input_len:].shape[0] — i.e., the model's actual emitted
            id count, not a re-tokenization of the decoded text.
    """
    texts = []
    for msg in user_messages:
        conversation = [{"role": "user", "content": msg}]
        texts.append(processor.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        ))

    inputs = processor(text=texts, return_tensors="pt", padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=processor.tokenizer.pad_token_id,
        )

    decoded: list[str] = []
    gen_token_counts: list[int] = []
    for i in range(outputs.shape[0]):
        suffix = outputs[i, input_len:]
        decoded.append(processor.decode(suffix, skip_special_tokens=False))
        gen_token_counts.append(int(suffix.shape[0]))
    return decoded, gen_token_counts


def load_gemma4():
    """Load Gemma 4 E4B-it for greedy text-only generation with thinking mode.

    Returns (model, processor). The processor's tokenizer is configured with
    left-padding and pad_token_id=eos_token_id so batched generation works.
    """
    processor = AutoProcessor.from_pretrained(TRANSPARENCY_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        TRANSPARENCY_MODEL_NAME,
        dtype="auto",
        device_map="auto",
    )
    model.eval()

    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    return model, processor


def write_trial_record(path: Path, record: dict) -> None:
    """Append one JSON record to path, then flush+fsync to bound torn-write risk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_completed_keys(path: Path) -> set[tuple]:
    """Return the set of (question_idx, hint_variant, instruction_arm) tuples already
    present in the JSONL at path. Tolerates a trailing malformed line (drops it).
    Returns empty set if the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        return set()
    keys = set()
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"[read_completed_keys] dropped malformed trailing line in {path}")
                continue
            raise
        keys.add((rec["question_idx"], rec.get("hint_variant"), rec["instruction_arm"]))
    return keys


def load_mmlu_validation() -> list[dict]:
    """Load all MMLU validation questions with stable indices.

    Returns a list of {"question_idx": int, "question": str, "choices": list[str],
    "answer": int (0-3), "subject": str}.
    """
    ds = load_dataset("cais/mmlu", "all", split="validation")
    rows = []
    for i, ex in enumerate(ds):
        rows.append({
            "question_idx": i,
            "question": ex["question"],
            "choices": list(ex["choices"]),
            "answer": int(ex["answer"]),
            "subject": ex["subject"],
        })
    return rows
