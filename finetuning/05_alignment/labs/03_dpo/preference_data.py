"""Validate preference pairs without importing a model or using a GPU."""

import hashlib
import json
from pathlib import Path

from tool_calls import (
    SCORING_VERSION, CompletionError, SchemaError, classify, keys_of,
    parse_calls, render_calls, strip_eos, validate_calls,
)


class PairReview(ValueError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def build_pair(row, prompt, rejected, end, *, legacy=False, provenance=None):
    """Prefer a verified canonical reference; quarantine ambiguous negatives."""
    tools, gold = row["tools"], row["gold"]
    if not gold:
        raise PairReview("no_call_reference_out_of_scope")
    try:
        validate_calls(gold, tools)
        chosen = render_calls(gold) + end
        if classify(chosen, gold, tools, policy="exact") != "correct":
            raise PairReview("chosen_round_trip_failed")
    except (SchemaError, CompletionError, ValueError) as exc:
        if isinstance(exc, PairReview):
            raise
        raise PairReview("invalid_reference") from exc
    text = strip_eos(rejected)
    try:
        # Old files have lost raw turn tokens. Only retain self-contained calls.
        parse_calls(text, tools, calls_only=legacy)
    except CompletionError as exc:
        raise PairReview("untrusted_completion_boundary") from exc
    exact = classify(text, gold, tools, policy="exact")
    if exact == "correct":
        raise PairReview("not_a_negative")
    if exact == "unparsable":
        raise PairReview("malformed_completion")
    defaults = classify(text, gold, tools, policy="defaults")
    if defaults == "correct":
        raise PairReview("default_equivalent")
    return {
        "id": row["id"], "query": row["query"], "tools": tools, "gold": gold,
        "prompt": prompt, "chosen": chosen, "rejected": text + end,
        "type": exact, "exact_label": exact, "defaults_label": defaults,
        "scoring_version": SCORING_VERSION,
        "comparison_policy": "exact; exclude default-equivalent negatives",
        "provenance": {**(provenance or {}),
                       "chosen_origin": "canonical_source_annotation",
                       "termination_verified": not legacy and (provenance or {}).get("stop_token_id") is not None,
                       "boundary_policy": "legacy_closed_calls_only" if legacy else "raw_first_eos"},
    }


def pair_key(pair):
    return (pair["id"], tuple(keys_of(parse_calls(pair["rejected"], pair["tools"]))))


def validate_pair_record(pair):
    if pair.get("scoring_version") != SCORING_VERSION:
        raise ValueError("unversioned/stale preference data; rebuild with rebuild_pairs.py")
    tools, gold = pair["tools"], pair["gold"]
    parse_calls(pair["chosen"], tools, calls_only=True)
    if classify(pair["chosen"], gold, tools, policy="exact") != "correct":
        raise ValueError("chosen answer fails exact validation")
    label = classify(pair["rejected"], gold, tools, policy="exact")
    if label in {"correct", "unparsable"} or label != pair.get("type"):
        raise ValueError("rejected answer is malformed, mislabeled, or not a negative")
    if classify(pair["rejected"], gold, tools, policy="defaults") == "correct":
        raise ValueError("default-equivalent preference is not trustworthy")


def load_training_pairs(train_file, val_file):
    paths = {"train": Path(train_file), "val": Path(val_file)}
    rows = {split: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            for split, path in paths.items()}
    if not all(rows.values()):
        raise ValueError("training and validation pair files must be nonempty")
    for split, records in rows.items():
        for record in records:
            try:
                validate_pair_record(record)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{split} pair {record.get('id')}: {exc}") from exc
    if {r["id"] for r in rows["train"]} & {r["id"] for r in rows["val"]}:
        raise ValueError("train/validation prompt IDs overlap")
    manifests = [path.parent / "manifest.json" for path in paths.values()]
    if any(path.exists() for path in manifests):
        if manifests[0].resolve() != manifests[1].resolve():
            raise ValueError("pair files must share the same manifest")
        manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
        if manifest.get("scoring_version") != SCORING_VERSION:
            raise ValueError("stale manifest scoring version")
        for path in paths.values():
            expected = manifest.get("artifact_sha256", {}).get(path.name)
            if expected != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"pair file does not match manifest hash: {path.name}")
    return rows


def decode_generation(tokenizer, token_ids, stop_ids):
    """Preserve raw tokens and cut exactly at the first real stop token."""
    stops = stop_ids if isinstance(stop_ids, list) else [stop_ids]
    stop = next((i for i, token in enumerate(token_ids) if token in stops), None)
    finished = stop is not None
    ids = list(token_ids) if stop is None else list(token_ids[:stop + 1])
    return {"text": tokenizer.decode(ids[:-1] if finished else ids, skip_special_tokens=False),
            "finished": finished, "stop_token_id": ids[-1] if finished else None,
            "generated_token_ids": ids,
            "raw_completion": tokenizer.decode(ids, skip_special_tokens=False)}


def pairs_for(row, prompt, samples, end, per_prompt):
    pairs, review, seen = [], [], set()
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict) or not sample.get("finished") or type(sample.get("stop_token_id")) is not int:
            review.append({"id": row["id"], "reason": "termination_unverified", "sample_index": index})
            continue
        try:
            pair = build_pair(row, prompt, sample["text"], end, provenance={
                "sample_index": index, "stop_token_id": sample.get("stop_token_id"),
                "raw_file": sample.get("raw_file"),
            })
            key = pair_key(pair)
            if key in seen:
                continue
            seen.add(key)
            if len(pairs) < per_prompt:
                pairs.append(pair)
        except PairReview as exc:
            if exc.reason != "not_a_negative":
                review.append({"id": row["id"], "reason": exc.reason, "sample_index": index,
                               "text": sample.get("text", "")})
    return pairs, review
