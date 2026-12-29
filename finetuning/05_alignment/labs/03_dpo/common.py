"""Shared settings, data handling, tool-call scoring and model loading."""

import hashlib
import json
import os
import re
from pathlib import Path

# Local checks must never claim a workstation GPU. HF Jobs sets HF_JOB_ID.
if not os.environ.get("HF_JOB_ID"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from datasets import load_dataset
from dotenv import find_dotenv, load_dotenv
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv(find_dotenv())

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL = "Qwen/Qwen3.5-0.8B"
DATASET = "Salesforce/xlam-function-calling-60k"
SEED = 42

CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
TYPE_MAP = {
    "str": "string", "int": "integer", "float": "number",
    "bool": "boolean", "list": "array", "dict": "object",
}


# ── 1. Files ──
def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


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


def to_json_schema(tool):
    properties, required = {}, []
    for name, spec in tool["parameters"].items():
        raw = str(spec.get("type", "str")).lower()
        base = raw.split(",")[0].split("[")[0].strip()
        properties[name] = {
            "type": TYPE_MAP.get(base, "string"),
            "description": spec.get("description", ""),
        }
        if spec.get("required", "optional" not in raw):
            required.append(name)
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def load_rows(split, limit):
    data = load_dataset(DATASET, split="train")
    data = data.filter(lambda row: split_of(row) == split).shuffle(seed=SEED)
    rows = []
    for row in data.select(range(min(limit, len(data)))):
        rows.append({
            "id": row["id"],
            "query": row["query"],
            "tools": [to_json_schema(tool) for tool in json.loads(row["tools"])],
            "gold": json.loads(row["answers"]),
        })
    return rows


# ── 3. Tool-call scoring ──
def convert(raw, json_type):
    if json_type == "string":
        return raw
    if json_type == "boolean" and raw.strip().lower() in ("true", "false"):
        return raw.strip().lower() == "true"
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_calls(text, tools):
    types = {
        tool["function"]["name"]: {
            name: spec["type"]
            for name, spec in tool["function"]["parameters"]["properties"].items()
        }
        for tool in tools
    }
    calls = []
    for name, body in CALL_RE.findall(text):
        name = name.strip()
        arguments = {
            key.strip(): convert(value, types.get(name, {}).get(key.strip(), "string"))
            for key, value in PARAM_RE.findall(body)
        }
        calls.append({"name": name, "arguments": arguments})
    return calls


def canonical(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    if isinstance(value, list):
        return [canonical(item) for item in value]
    if isinstance(value, dict):
        return {key: canonical(item) for key, item in value.items()}
    return value


def keys_of(calls):
    return sorted(
        json.dumps([call["name"], canonical(call["arguments"])], sort_keys=True)
        for call in calls
    )


def classify(text, gold, tools):
    calls = parse_calls(text, tools)
    if not calls:
        if "<tool_call>" in text:
            return "unparsable"
        return "correct" if not gold else "no_call"
    if sorted(c["name"] for c in calls) != sorted(c["name"] for c in gold):
        return "wrong_function_or_count"
    return "correct" if keys_of(calls) == keys_of(gold) else "wrong_arguments"


# ── 4. Model ──
def model_dtype():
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
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=model_dtype())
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
    )
