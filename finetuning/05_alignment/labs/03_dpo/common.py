"""Shared settings, data handling, tool-call scoring and model loading."""

import hashlib
import json
import os
from pathlib import Path

# Local checks must never claim a workstation GPU. HF Jobs sets HF_JOB_ID.
if not os.environ.get("HF_JOB_ID"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL = "Qwen/Qwen3.5-0.8B"
DATASET = "Salesforce/xlam-function-calling-60k"
SEED = 42

from tool_calls import (  # Re-export the versioned, CPU-only scoring API.
    CALL_RE, PARAM_RE, TYPE_MAP, SCORING_VERSION, POLICIES, SchemaError,
    CompletionError, canonical, classify, convert, keys_of, parse_calls,
    render_call, render_calls, strip_eos, to_json_schema, validate_calls,
)

MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
DATASET_REVISION = "26d14ebfe18b1f7b524bd39b404b50af5dc97866"


# ── 1. Files ──
def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)


# ── 2. Dataset ──
def split_of(row, val_pct=4, test_pct=4):
    # Grouped by tool set, so rows sharing tools stay in one split
    key = "|".join(sorted(tool["name"] for tool in json.loads(row["tools"])))
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    if bucket < val_pct:
        return "validation"
    if bucket < val_pct + test_pct:
        return "test"
    return "train"


def load_rows(split, limit):
    from datasets import load_dataset
    if limit <= 0:
        raise ValueError("limit must be positive")
    data = load_dataset(DATASET, revision=DATASET_REVISION, split="train")
    data = data.filter(lambda row: split_of(row) == split).shuffle(seed=SEED)
    rows, skipped = [], 0
    for row in data:
        try:
            tools = [to_json_schema(tool) for tool in json.loads(row["tools"])]
            if len({t["function"]["name"] for t in tools}) != len(tools):
                raise SchemaError("duplicate function definitions")
            gold = json.loads(row["answers"])
            validate_calls(gold, tools)
        except (SchemaError, KeyError, ValueError):
            skipped += 1
            continue
        rows.append({"id": row["id"], "query": row["query"], "tools": tools, "gold": gold})
        if len(rows) >= limit:
            break
    print(f"{split}: {len(rows)} valid source rows; {skipped} schema/reference rows skipped", flush=True)
    if not rows:
        raise ValueError(f"{split}: no valid source rows")
    return rows


# ── 4. Model ──
def model_dtype():
    import torch
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def align_generation_tokens(model, tokenizer):
    """Stop at the chat template's EOS as well as existing model stop tokens."""
    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer must define an EOS token")
    existing = model.generation_config.eos_token_id
    stop_ids = existing if isinstance(existing, list) else ([] if existing is None else [existing])
    stop_ids = list(dict.fromkeys([tokenizer.eos_token_id, *stop_ids]))
    model.generation_config.eos_token_id = stop_ids[0] if len(stop_ids) == 1 else stop_ids
    model.generation_config.pad_token_id = tokenizer.pad_token_id


def load_model(model_path, adapter=None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    revision = MODEL_REVISION if model_path == MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, revision=revision, dtype=model_dtype())
    if adapter:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    align_generation_tokens(model, tokenizer)
    print(f"Generation EOS ids: {model.generation_config.eos_token_id}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), tokenizer


def render_prompt(tokenizer, query, tools):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": query}],
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
