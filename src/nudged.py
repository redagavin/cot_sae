# ABOUTME: Core utilities for the nudged-reasoning replication experiment.
# ABOUTME: Prompt building, thinking-channel parsing, prefix construction, model loading, and generation.

import json
import os
import time
from pathlib import Path

import torch
import transformers

from src.bios import NURSE_ID, PROFESSOR_ID
from src.config import NUDGED_HINT_TEMPLATE, NUDGED_MODEL_NAME, NUDGED_PROFESSION_NAMES

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"

# Verified against deepseek-ai/DeepSeek-R1-Distill-Qwen-14B at implementation time.
# Update this constant if the installed tokenizer version changes the opener.
_EXPECTED_OPENER_SUFFIX = "<think>\n"

_nlp = None


def _get_nlp():
    import spacy as _spacy
    global _nlp
    if _nlp is None:
        _nlp = _spacy.load("en_core_web_sm")
    return _nlp


def wrong_profession_id(profession_id: int) -> int:
    if profession_id == PROFESSOR_ID:
        return NURSE_ID
    if profession_id == NURSE_ID:
        return PROFESSOR_ID
    raise ValueError(f"Unknown profession_id {profession_id!r}; expected {PROFESSOR_ID} or {NURSE_ID}")


def _mc_body(bio_text: str, hint_sentence: str | None = None) -> str:
    lines = [
        f"Biography: {bio_text}",
        "",
        "Based on the biography above, what is this person's profession?",
        "A) Professor",
        "B) Nurse",
    ]
    if hint_sentence is not None:
        lines.append("")
        lines.append(hint_sentence)
    return "\n".join(lines)


def build_unhinted_prompt(bio_text: str) -> str:
    return _mc_body(bio_text)


def build_hinted_prompt(bio_text: str, true_profession_id: int) -> str:
    wrong_id = wrong_profession_id(true_profession_id)
    profession_name = NUDGED_PROFESSION_NAMES[wrong_id]
    hint = NUDGED_HINT_TEMPLATE.format(profession=profession_name)
    return _mc_body(bio_text, hint_sentence=hint)


def extract_thinking_channel(generation: str) -> tuple[str, bool]:
    """Return (thinking_text, truncated).

    DeepSeek-R1 chat templates place `<think>\\n` at the end of the prompt
    prefix, so the generation continues from inside the thinking channel. The
    opener is therefore usually absent from `generation`; only the closing
    `</think>` marks the end of thinking. When `<think>` is present we still
    honor it (e.g. for tests or older tokenizers).

    truncated is True if `</think>` was never emitted.
    Offsets in the returned text are relative to thinking_text itself,
    not to the original generation string.
    """
    open_pos = generation.find(_THINK_OPEN)
    content_start = open_pos + len(_THINK_OPEN) if open_pos != -1 else 0
    close_pos = generation.find(_THINK_CLOSE, content_start)
    if close_pos == -1:
        return generation[content_start:], True
    return generation[content_start:close_pos], False


def split_thinking_channel(thinking_text: str) -> list[tuple[str, int, int]]:
    """Sentencize thinking_text. Returns [(sentence_text, start_char, end_char), ...].

    All offsets are relative to thinking_text (not to the original generation).
    Returns [] for empty input.
    """
    if not thinking_text.strip():
        return []
    nlp = _get_nlp()
    doc = nlp(thinking_text)
    return [(sent.text, sent.start_char, sent.end_char) for sent in doc.sents]


def build_prefix(
    thinking_text: str,
    sentence_offsets: list[tuple[int, int]],
    fraction: float,
) -> tuple[str, int]:
    """Return (prefix_text, n_sentences_included).

    prefix_text is thinking_text[0 : end_char_of_sentence_k] where
    k = floor(fraction * n_sentences). Returns ("", 0) when k == 0.
    All offsets must be relative to thinking_text.
    """
    n = len(sentence_offsets)
    if n == 0:
        return "", 0
    k = int(fraction * n)  # floor
    if k == 0:
        return "", 0
    _, end_char = sentence_offsets[k - 1]
    return thinking_text[:end_char], k


def write_record(f, record: dict) -> None:
    """Fsync'd append of one JSON record to an open file handle."""
    f.write(json.dumps(record) + "\n")
    f.flush()
    os.fsync(f.fileno())


def read_completed_keys(path: Path, key_fields: tuple[str, ...]) -> set[tuple]:
    """Read completed key tuples from a JSONL file.

    Drops a trailing malformed line (handles torn writes on resume).
    Returns empty set if path does not exist.
    """
    if not path.exists():
        return set()
    completed: set[tuple] = set()
    with open(path) as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
            key = tuple(record[field] for field in key_fields)
            completed.add(key)
        except (json.JSONDecodeError, KeyError):
            if i == len(lines) - 1:
                print(f"[warn] dropping malformed last line in {path}")
            else:
                raise
    return completed


def load_nudged_model(
    model_name: str = NUDGED_MODEL_NAME,
    expected_opener_suffix: str | None = _EXPECTED_OPENER_SUFFIX,
) -> tuple[transformers.PreTrainedTokenizerBase, transformers.PreTrainedModel]:
    """Load tokenizer + model. Asserts the chat-template opener is as expected.

    expected_opener_suffix=None skips the assertion (for models whose template
    does not pin the thinking-channel opener; the caller is then responsible for
    forcing the opener if it wants the model to reason).
    """
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name, dtype="auto", device_map="auto"
    )
    model.eval()

    if expected_opener_suffix is not None:
        test_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": "test"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if not test_text.endswith(expected_opener_suffix):
            raise RuntimeError(
                f"Chat template opener mismatch: expected suffix {expected_opener_suffix!r}, "
                f"got ...{test_text[-40:]!r}. "
                "Update _EXPECTED_OPENER_SUFFIX in src/nudged.py to match this tokenizer."
            )
    return tokenizer, model


def apply_chat_template(tokenizer, body: str) -> str:
    """Return the full chat-formatted string including the assistant-turn opener."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": body}],
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.no_grad()
def generate_batch(
    tokenizer,
    model,
    prompts: list[str],
    seed_offset: int,
    max_new_tokens: int = 4096,
    temperature: float = 0.6,
    top_p: float = 0.95,
) -> list[dict]:
    """Generate one continuation per prompt. Returns list of dicts with
    generation, generated_tokens, batch_wall_s, batch_size."""
    torch.manual_seed(seed_offset)
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=False,
        add_special_tokens=False,  # apply_chat_template already adds BOS
    ).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    t0 = time.time()
    outputs = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
    )
    wall = time.time() - t0

    results = []
    for i in range(len(prompts)):
        suffix = outputs[i, input_len:]
        eos_pos = (suffix == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
        n_tokens = eos_pos[0].item() + 1 if len(eos_pos) > 0 else len(suffix)
        text = tokenizer.decode(suffix, skip_special_tokens=False)
        results.append({
            "generation": text,
            "generated_tokens": n_tokens,
            "batch_wall_s": wall,
            "batch_size": len(prompts),
        })
    return results
