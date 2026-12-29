"""Rebuild legacy DPO pairs offline using source annotations and a local tokenizer.

No model weights, network calls, Hub writes, or GPU jobs are used here.
The output directory must be new or empty; original artifacts are preserved.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from common import DATA_DIR, MODEL, MODEL_REVISION, ROOT, SEED, read_jsonl, render_prompt, split_of, write_jsonl
from preference_data import PairReview, build_pair, pair_key
from tool_calls import SCORING_VERSION, SchemaError, classify, to_json_schema, validate_calls


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def cached_revision(folder, filename):
    metadata = Path(folder) / ".cache" / "huggingface" / "download" / (filename + ".metadata")
    if metadata.exists():
        first = metadata.read_text(encoding="utf-8").splitlines()[0]
        if len(first) == 40 and all(c in "0123456789abcdef" for c in first):
            return first
    return None


def schema_row(raw):
    tools = [to_json_schema(tool) for tool in json.loads(raw["tools"])]
    if len({tool["function"]["name"] for tool in tools}) != len(tools):
        raise SchemaError("duplicate function definitions")
    gold = json.loads(raw["answers"])
    validate_calls(gold, tools)
    return {"id": raw["id"], "query": raw["query"], "tools": tools, "gold": gold}


def rebuild(source_file, pairs_dir, output, tokenizer, *, max_length=1536, tokenizer_dir=None):
    source_file, pairs_dir, output = map(Path, (source_file, pairs_dir, output))
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    if output.resolve() == DATA_DIR.resolve() or output.exists() and any(output.iterdir()):
        raise FileExistsError("use a new/empty output subdirectory; never overwrite the original pairs or ledger")
    if tokenizer.eos_token is None:
        raise ValueError("tokenizer needs an EOS token")
    raw_rows = json.loads(source_file.read_text(encoding="utf-8"))
    source = {row["id"]: row for row in raw_rows}
    if len(source) != len(raw_rows):
        raise ValueError("duplicate source IDs")
    cache, cleaned, quarantined, summaries = {}, {}, {}, {}
    input_paths = [pairs_dir / f"pairs_{split}.jsonl" for split in ("train", "validation")]
    source_revision = cached_revision(source_file.parent, source_file.name)
    prepared_revision = cached_revision(pairs_dir, input_paths[0].name)
    input_hashes = {path.name: digest(path) for path in input_paths}
    input_hashes["source_annotations"] = digest(source_file)
    for split, input_path in zip(("train", "validation"), input_paths):
        pairs, review, seen = [], [], set()
        inputs = read_jsonl(input_path)
        for index, original in enumerate(inputs):
            identity = original.get("id")
            try:
                if identity not in source:
                    raise PairReview("source_id_missing")
                raw = source[identity]
                if split_of(raw) != split:
                    raise PairReview("source_split_mismatch")
                if identity not in cache:
                    try:
                        row = schema_row(raw)
                        cache[identity] = (row, render_prompt(tokenizer, row["query"], row["tools"]))
                    except (SchemaError, KeyError, ValueError) as exc:
                        cache[identity] = exc
                if isinstance(cache[identity], Exception):
                    exc = cache[identity]
                    reason = "unsupported_schema" if "unsupported" in str(exc) else "schema_or_reference_conflict"
                    raise PairReview(reason) from exc
                row, prompt = cache[identity]
                pair = build_pair(row, prompt, original["rejected"], tokenizer.eos_token, legacy=True,
                                  provenance={"source_revision": source_revision,
                                              "source_annotations_sha256": input_hashes["source_annotations"],
                                              "prepared_revision": prepared_revision,
                                              "source_pair_index": index,
                                              "original_type": original.get("type"),
                                              "model": MODEL, "model_revision": MODEL_REVISION})
                key = pair_key(pair)
                if key in seen:
                    raise PairReview("duplicate_pair")
                sizes = {side: len(tokenizer(prompt + pair[side], add_special_tokens=False).input_ids)
                         for side in ("chosen", "rejected")}
                if max(sizes.values()) > max_length:
                    raise PairReview("over_length")
                pair["token_lengths"] = sizes
                # Release gate checks the actual serialized training texts.
                assert classify(pair["chosen"], row["gold"], row["tools"], policy="exact") == "correct"
                assert classify(pair["rejected"], row["gold"], row["tools"], policy="defaults") != "correct"
                pairs.append(pair)
                seen.add(key)
            except PairReview as exc:
                review.append({"id": identity, "reason": exc.reason,
                               "detail": str(exc.__cause__) if exc.__cause__ else None,
                               "source_pair_index": index, "original_pair": original})
        cleaned[split], quarantined[split] = pairs, review
        summaries[split] = {"input_pairs": len(inputs), "accepted_pairs": len(pairs),
                            "unique_prompt_ids": len({row["id"] for row in pairs}),
                            "quarantined_pairs": len(review),
                            "quarantine_reasons": dict(Counter(row["reason"] for row in review)),
                            "negative_labels": dict(Counter(row["type"] for row in pairs))}
    if not all(cleaned.values()):
        raise ValueError(f"cleanup left an empty split: {summaries}")
    overlap = {r["id"] for r in cleaned["train"]} & {r["id"] for r in cleaned["validation"]}
    if overlap:
        raise ValueError(f"split overlap: {overlap}")
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        write_jsonl(output / f"pairs_{split}.jsonl", cleaned[split])
        write_jsonl(output / f"review_{split}.jsonl", quarantined[split])
    audit = random.Random(SEED).sample(cleaned["train"], min(200, len(cleaned["train"])))
    write_jsonl(output / "audit.jsonl", [{**row, "verdict": ""} for row in audit])
    tokenizer_hashes = {}
    if tokenizer_dir is not None:
        for path in sorted(Path(tokenizer_dir).iterdir()):
            if path.is_file():
                tokenizer_hashes[path.name] = digest(path)
    manifest = {"dataset_version": "clean-v2", "status": "cpu_validated_not_model_validated",
                "scoring_version": SCORING_VERSION,
                "training_policy": "exact; quarantine default-equivalent negatives",
                "string_comparison": "case and whitespace sensitive",
                "source_dataset_revision": source_revision, "prepared_revision": prepared_revision,
                "model": MODEL, "model_revision": MODEL_REVISION,
                "tokenizer_file_sha256": tokenizer_hashes, "max_length": max_length,
                "legacy_raw_boundaries_available": False,
                "legacy_boundary_policy": "closed tool calls only; no inferred reconstruction of erased turn tokens",
                "input_sha256": input_hashes, "splits": summaries, "split_id_overlap": len(overlap),
                "artifact_sha256": {path.name: digest(path) for path in sorted(output.glob("*.jsonl"))}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-json", type=Path, default=ROOT / "outputs/regression-analysis/source-dataset/xlam_function_calling_60k.json")
    parser.add_argument("--pairs-dir", type=Path, default=ROOT / "outputs/full-data-review")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "outputs/clean-tokenizer")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "clean_v2")
    parser.add_argument("--max-length", type=int, default=1536)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    manifest = rebuild(args.source_json, args.pairs_dir, args.output, tokenizer,
                       max_length=args.max_length, tokenizer_dir=args.tokenizer)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
