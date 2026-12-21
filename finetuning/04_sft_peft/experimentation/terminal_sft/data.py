"""Load, render, filter, split, and leak-check Terminal-Corpus adapter rows.

Subcommands (run from the project directory):
  fetch         download raw parquet subsets, benchmark prompts, and the
                Terminus 2 parser and template at the pinned revisions
  stats         length statistics on a sample, before any filtering
  prepare       data prep: full scan, every rejection reason counted, leak
                check, length filter, task-group train/val split
  check-format  format check: rendered rows carry the Terminus 2 template,
                assistant turns parse with the real Terminus 2 parser, and
                labels cover assistant turns only

Each row is counted under its first rejection reason. Over-length rows are
rejected, never truncated. Dividers use box-drawing characters; labels end
with a colon.
"""

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

DIVIDER = "─" * 72
CHUNK_ROWS = 32
MAX_INFLIGHT_CHUNKS = 16
PROGRESS_EVERY = 2000

# Markers inside the first user message of a Terminus 2 JSON row, from the
# pinned template terminus-json-plain.txt.
TASK_START = "Task Description:\n"
TASK_END = "\n\nCurrent terminal state:"

CANDIDATE_SCHEMA = pa.schema([
    pa.field("subset", pa.string()),
    pa.field("task", pa.string()),
    pa.field("trial_name", pa.string()),
    pa.field("num_tokens", pa.int32()),
    pa.field("messages", pa.list_(pa.struct([
        pa.field("content", pa.string()),
        pa.field("role", pa.string()),
    ]))),
])

WORKER_STATE = {}


def load_config(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def render_kwargs(config):
    model = config["model"]
    return {
        "reasoning_effort": model["reasoning_effort"],
        "current_date": model["current_date"],
    }


def load_tokenizer(config):
    from transformers import AutoTokenizer
    model = config["model"]
    return AutoTokenizer.from_pretrained(model["name"], revision=model["revision"])


def canary_patterns(config):
    guid = re.escape(config["benchmark"]["canary_guid"])
    raw = [
        guid,
        r"harbor[-_]?canary",
        r"do\s+not\s+train",
        r"not\s+for\s+training",
        r"terminal[-_]?bench",
        r"tbench",
        r"laude[-_]?institute",
    ]
    return [re.compile(pattern, re.IGNORECASE) for pattern in raw]


def iter_rows(config, limit=0):
    """Stream rows round-robin across the configured subset files.

    Round-robin keeps a capped scan proportional across subsets: reading
    files sequentially would fill a small scan_limit from the first file
    only and silently drop the other subsets.
    """
    raw_dir = Path(config["data"]["raw_dir"])
    active = []
    for subset in config["data"]["subsets"]:
        path = raw_dir / f"{subset}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run: python data.py fetch")
        active.append((subset, pq.ParquetFile(path).iter_batches(batch_size=64)))
    scanned = 0
    while active:
        for entry in list(active):
            subset, batches = entry
            try:
                batch = next(batches)
            except StopIteration:
                active.remove(entry)
                continue
            for row in batch.to_pylist():
                yield {
                    "subset": subset,
                    "task": row.get("task") or "",
                    "trial_name": row.get("trial_name") or "",
                    "messages": row.get("conversations"),
                }
                scanned += 1
                if limit and scanned >= limit:
                    return


def schema_problem(messages):
    """First rejection reason for an unusable conversation, else None."""
    if not isinstance(messages, list) or not messages:
        return "schema_empty"
    roles = []
    for message in messages:
        if not isinstance(message, dict):
            return "schema_message"
        role = message.get("role")
        content = message.get("content")
        if role not in ("user", "assistant"):
            return "schema_role"
        if not isinstance(content, str) or not content.strip():
            return "schema_content"
        roles.append(role)
    if roles[0] != "user" or roles[-1] != "assistant":
        return "schema_endpoints"
    if any(left == right for left, right in zip(roles, roles[1:])):
        return "schema_alternation"
    return None


def conversation_digest(messages):
    digest = hashlib.sha256()
    for message in messages:
        digest.update(message["role"].encode())
        digest.update(b"\x00")
        digest.update(message["content"].encode())
        digest.update(b"\x00")
    return digest.hexdigest()


def extract_task_text(messages):
    """Task instruction inside the first user message of a Terminus 2 row."""
    first = messages[0]["content"]
    start = first.find(TASK_START)
    end = first.find(TASK_END)
    if start != -1 and end > start:
        return first[start + len(TASK_START):end]
    return first


def word_ngrams(text, size):
    words = re.findall(r"[a-z0-9]+", text.lower())
    if not words:
        return set()
    if len(words) <= size:
        return {tuple(words)}
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def load_benchmark_ngrams(config):
    """Benchmark prompt n-grams mapped to the tasks they came from."""
    prompts_dir = Path(config["benchmark"]["prompts_dir"])
    size = config["benchmark"]["leak_ngram"]
    grams = {}
    for path in sorted(prompts_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
        for gram in word_ngrams(text, size):
            grams.setdefault(gram, set()).add(path.stem)
    if not grams:
        raise ValueError(f"no benchmark prompts found in {prompts_dir}; run: python data.py fetch")
    return grams


def benchmark_overlap(task_text, benchmark_grams, size):
    shared = word_ngrams(task_text, size) & benchmark_grams.keys()
    if not shared:
        return None
    tasks = sorted({task for gram in shared for task in benchmark_grams[gram]})
    return tasks, len(shared)


def find_canary(messages, patterns):
    for message in messages:
        for pattern in patterns:
            if pattern.search(message["content"]):
                return pattern.pattern
    return None


def render_conversation(tokenizer, messages, kwargs):
    """Render one conversation; labels cover assistant turns only.

    Uses the tokenizer's native assistant mask (response_template), the same
    mechanism the serving stack applies at evaluation time.
    """
    out = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
        **kwargs,
    )
    input_ids = out["input_ids"]
    mask = list(out["assistant_masks"])
    labels = [token if keep else -100 for token, keep in zip(input_ids, mask)]
    return input_ids, labels, mask


def independent_mask(tokenizer, messages, kwargs):
    """Assistant mask derived without the template's mask support.

    The Muse template renders `<|begin_of_text|>` then one
    `<|start|>role[<space>to=recipient]<|message|>content<end>` block per
    message, and escapes `<|` inside content, so blocks tokenize separately
    and concatenate exactly. Used to verify the native mask in the format check.
    """
    text = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    bos = "<|begin_of_text|>"
    if not text.startswith(bos):
        raise ValueError("rendered text does not start with the BOS token")
    input_ids = tokenizer(bos, add_special_tokens=False)["input_ids"]
    mask = [0] * len(input_ids)
    for block in text[len(bos):].split("<|start|>"):
        if not block:
            continue
        header = block.split("<|message|>", 1)[0]
        role = header.split(" to=", 1)[0]
        block_ids = tokenizer("<|start|>" + block, add_special_tokens=False)["input_ids"]
        input_ids.extend(block_ids)
        mask.extend([1 if role == "assistant" else 0] * len(block_ids))
    return input_ids, mask


def init_worker(model_name, revision, kwargs):
    from transformers import AutoTokenizer
    WORKER_STATE["tokenizer"] = AutoTokenizer.from_pretrained(model_name, revision=revision)
    WORKER_STATE["kwargs"] = kwargs


def count_chunk(chunk):
    """Token-count a chunk of (index, messages) pairs inside a worker."""
    tokenizer = WORKER_STATE["tokenizer"]
    kwargs = WORKER_STATE["kwargs"]
    results = []
    for index, messages in chunk:
        try:
            out = tokenizer.apply_chat_template(
                messages, tokenize=True, return_dict=True, **kwargs)
            results.append((index, len(out["input_ids"]), None))
        except Exception as exc:
            results.append((index, None, f"{type(exc).__name__}: {exc}"[:200]))
    return results


def percentile(ordered, fraction):
    if not ordered:
        return 0
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def length_summary(lengths):
    ordered = sorted(lengths)
    return {
        "count": len(ordered),
        "min": ordered[0] if ordered else 0,
        "p50": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "p99": percentile(ordered, 0.99),
        "max": ordered[-1] if ordered else 0,
        "mean": round(sum(ordered) / len(ordered), 1) if ordered else 0,
    }


def row_table(row, num_tokens):
    return pa.Table.from_pylist([{
        "subset": row["subset"],
        "task": row["task"],
        "trial_name": row["trial_name"],
        "num_tokens": num_tokens,
        "messages": row["messages"],
    }], schema=CANDIDATE_SCHEMA)


def group_key(row):
    return (row["subset"], row["task"] or row["trial_name"])


def cmd_fetch(config):
    data_cfg = config["data"]
    bench_cfg = config["benchmark"]
    agent_cfg = config["agent"]

    def download(url, destination):
        destination = Path(destination)
        if destination.exists():
            print(f"exists: {destination}")
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading: {url}")
        with urllib.request.urlopen(url, timeout=120) as response, \
                open(destination, "wb") as handle:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                handle.write(block)
        print(f"saved: {destination} ({destination.stat().st_size} bytes)")

    revision = data_cfg["revision"]
    for subset in data_cfg["subsets"]:
        url = (f"https://huggingface.co/datasets/{data_cfg['dataset']}"
               f"/resolve/{revision}/dataset_adapters/{subset}.parquet")
        download(url, Path(data_cfg["raw_dir"]) / f"{subset}.parquet")

    tree_url = (f"https://api.github.com/repos/{bench_cfg['repo']}"
                f"/git/trees/{bench_cfg['revision']}?recursive=1")
    with urllib.request.urlopen(tree_url, timeout=60) as response:
        tree = json.load(response)
    prefix = bench_cfg["task_prefix"]
    instructions = sorted(
        item["path"] for item in tree["tree"]
        if item["path"].startswith(prefix) and item["path"].endswith("/instruction.md"))
    expected = bench_cfg["expected_tasks"]
    if len(instructions) != expected:
        raise ValueError(f"expected {expected} benchmark tasks, found {len(instructions)}")
    for path in instructions:
        name = path.split("/")[1]
        url = (f"https://raw.githubusercontent.com/{bench_cfg['repo']}"
               f"/{bench_cfg['revision']}/{path}")
        download(url, Path(bench_cfg["prompts_dir"]) / f"{name}.md")
    print(f"benchmark prompts: {len(instructions)} tasks at {bench_cfg['tag']}")

    harbor = (f"https://raw.githubusercontent.com/{agent_cfg['harbor_repo']}"
              f"/{agent_cfg['harbor_revision']}")
    vendor_dir = Path(agent_cfg["vendor_dir"])
    download(f"{harbor}/{agent_cfg['parser_source']}", vendor_dir / "terminus_json_plain_parser.py")
    download(f"{harbor}/{agent_cfg['template_source']}", vendor_dir / "terminus-json-plain.txt")


def cmd_stats(config, limit):
    """Length statistics on a sample, before any filtering (old lesson)."""
    data_cfg = config["data"]
    sample = data_cfg["stats_sample_rows"]
    tokenizer = load_tokenizer(config)
    kwargs = render_kwargs(config)
    char_lengths = []
    token_lengths = []
    for row in iter_rows(config, limit or sample):
        messages = row["messages"]
        if schema_problem(messages):
            continue
        char_lengths.append(sum(len(m["content"]) for m in messages))
        if len(token_lengths) < sample:
            out = tokenizer.apply_chat_template(
                messages, tokenize=True, return_dict=True, **kwargs)
            token_lengths.append(len(out["input_ids"]))
    print(DIVIDER)
    print("Length statistics (no filtering applied)")
    print(DIVIDER)
    print(f"rows scanned for char lengths: {len(char_lengths)}")
    print(f"char length stats: {length_summary(char_lengths)}")
    print(f"rows tokenized: {len(token_lengths)}")
    print(f"token length stats: {length_summary(token_lengths)}")
    max_length = data_cfg["max_length"]
    over = sum(1 for n in token_lengths if n > max_length)
    print(f"sample rows over {max_length} tokens: {over} of {len(token_lengths)}")


def cmd_prepare(config, limit, workers):
    data_cfg = config["data"]
    max_length = data_cfg["max_length"]
    prepared_dir = Path(data_cfg["prepared_dir"])
    prepared_dir.mkdir(parents=True, exist_ok=True)
    patterns = canary_patterns(config)
    benchmark_grams = load_benchmark_ngrams(config)
    ngram_size = config["benchmark"]["leak_ngram"]
    marker = config["agent"]["template_marker"]
    kwargs = render_kwargs(config)
    model = config["model"]

    counts = Counter()
    lengths = []
    overlap_examples = []
    first_error = None
    seen_digests = set()
    meta = {}
    candidates_path = prepared_dir / "candidates.parquet"
    writer = pq.ParquetWriter(candidates_path, CANDIDATE_SCHEMA)
    pending = []
    inflight = []
    index = 0

    def collect(future):
        nonlocal first_error
        for idx, num_tokens, error in future.result():
            row = meta.pop(idx)
            if error:
                counts["encode_error"] += 1
                if first_error is None:
                    first_error = error
            elif num_tokens > max_length:
                counts["over_length"] += 1
                lengths.append(num_tokens)
            else:
                counts["accepted"] += 1
                lengths.append(num_tokens)
                writer.write_table(row_table(row, num_tokens))

    def submit():
        chunk = [(idx, row["messages"]) for idx, row in pending]
        for idx, row in pending:
            meta[idx] = row
        inflight.append(pool.submit(count_chunk, chunk))
        pending.clear()
        while len(inflight) >= MAX_INFLIGHT_CHUNKS:
            collect(inflight.pop(0))

    with ProcessPoolExecutor(
            max_workers=workers,
            initializer=init_worker,
            initargs=(model["name"], model["revision"], kwargs)) as pool:
        for row in iter_rows(config, limit or data_cfg["scan_limit"]):
            index += 1
            counts["scanned"] += 1
            messages = row["messages"]
            reason = schema_problem(messages)
            if reason is None and find_canary(messages, patterns):
                reason = "canary"
            if reason is None:
                digest = conversation_digest(messages)
                if digest in seen_digests:
                    reason = "duplicate_conversation"
                else:
                    seen_digests.add(digest)
            if reason is None and marker not in messages[0]["content"]:
                reason = "no_terminus_template"
            if reason is None:
                overlap = benchmark_overlap(
                    extract_task_text(messages), benchmark_grams, ngram_size)
                if overlap:
                    reason = "benchmark_overlap"
                    if len(overlap_examples) < 20:
                        overlap_examples.append({
                            "trial_name": row["trial_name"],
                            "benchmark_tasks": overlap[0],
                            "shared_ngrams": overlap[1],
                        })
            if reason:
                counts[reason] += 1
            else:
                pending.append((index, row))
                if len(pending) >= CHUNK_ROWS:
                    submit()
            if counts["scanned"] % PROGRESS_EVERY == 0:
                print(f"progress: scanned={counts['scanned']} "
                      f"accepted={counts['accepted']} "
                      f"over_length={counts['over_length']} "
                      f"inflight={len(inflight)}", flush=True)
        if pending:
            submit()
        while inflight:
            collect(inflight.pop(0))
    writer.close()

    split = split_candidates(candidates_path, prepared_dir, config, patterns,
                             benchmark_grams, ngram_size)
    report = build_report(config, counts, lengths, overlap_examples,
                          first_error, split)
    report_path = prepared_dir / "prep_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_report(report, max_length)
    passed = report["prep"]["passed"]
    print(DIVIDER)
    verdict = "PASS" if passed else "FAIL"
    print(f"DATA PREP {verdict}: {counts['accepted']} rows fit {max_length} tokens "
          f"(minimum {config['prep']['min_pool_rows']}); accepted-set overlap "
          f"with benchmark prompts: {split['accepted_overlap']}; "
          f"accepted-set canary hits: {split['accepted_canary']}")
    print(f"report: {report_path}")
    return 0 if passed else 1


def split_candidates(candidates_path, prepared_dir, config, patterns,
                     benchmark_grams, ngram_size):
    """Task-group train/val split plus a re-check of the accepted set."""
    data_cfg = config["data"]
    val_fraction = data_cfg["val_fraction"]
    seed = data_cfg["seed"]

    groups = Counter()
    total = 0
    for batch in pq.ParquetFile(candidates_path).iter_batches(
            batch_size=256, columns=["subset", "task", "trial_name"]):
        for row in batch.to_pylist():
            groups[group_key(row)] += 1
            total += 1

    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    target = max(1, int(total * val_fraction))
    val_keys = set()
    val_rows = 0
    for key in keys:
        if val_rows >= target:
            break
        val_keys.add(key)
        val_rows += groups[key]

    train_path = prepared_dir / "train.parquet"
    val_path = prepared_dir / "val.parquet"
    train_writer = pq.ParquetWriter(train_path, CANDIDATE_SCHEMA)
    val_writer = pq.ParquetWriter(val_path, CANDIDATE_SCHEMA)
    train_rows = 0
    accepted_overlap = 0
    accepted_canary = 0
    for batch in pq.ParquetFile(candidates_path).iter_batches(batch_size=128):
        rows = batch.to_pylist()
        for row in rows:
            messages = row["messages"]
            if find_canary(messages, patterns):
                accepted_canary += 1
            if benchmark_overlap(extract_task_text(messages), benchmark_grams, ngram_size):
                accepted_overlap += 1
        train_part = [r for r in rows if group_key(r) not in val_keys]
        val_part = [r for r in rows if group_key(r) in val_keys]
        if train_part:
            train_writer.write_table(pa.Table.from_pylist(train_part, schema=CANDIDATE_SCHEMA))
            train_rows += len(train_part)
        if val_part:
            val_writer.write_table(pa.Table.from_pylist(val_part, schema=CANDIDATE_SCHEMA))
    train_writer.close()
    val_writer.close()
    return {
        "candidates": total,
        "train_rows": train_rows,
        "val_rows": total - train_rows,
        "task_groups": len(groups),
        "val_groups": len(val_keys),
        "accepted_overlap": accepted_overlap,
        "accepted_canary": accepted_canary,
        "train_path": str(train_path),
        "val_path": str(val_path),
    }


def build_report(config, counts, lengths, overlap_examples, first_error, split):
    min_rows = config["prep"]["min_pool_rows"]
    passed = (counts["accepted"] >= min_rows
              and split["accepted_overlap"] == 0
              and split["accepted_canary"] == 0)
    return {
        "config": config,
        "counts": dict(counts),
        "length_stats_tokens": length_summary(lengths),
        "max_length": config["data"]["max_length"],
        "overlap_examples": overlap_examples,
        "first_encode_error": first_error,
        "split": split,
        "prep": {
            "min_rows": min_rows,
            "accepted": counts["accepted"],
            "accepted_overlap": split["accepted_overlap"],
            "accepted_canary": split["accepted_canary"],
            "passed": passed,
        },
    }


def print_report(report, max_length):
    print(DIVIDER)
    print("Data prep report")
    print(DIVIDER)
    for reason, count in sorted(report["counts"].items()):
        print(f"{reason}: {count}")
    stats = report["length_stats_tokens"]
    print(f"length stats (tokens): min={stats['min']} p50={stats['p50']} "
          f"p90={stats['p90']} p99={stats['p99']} max={stats['max']} mean={stats['mean']}")
    print(f"rows over {max_length} tokens: {report['counts'].get('over_length', 0)}")
    print(f"benchmark overlap rejected: {report['counts'].get('benchmark_overlap', 0)}")
    for example in report["overlap_examples"][:5]:
        print(f"  overlap example: {example}")
    print(f"canary rejected: {report['counts'].get('canary', 0)}")
    if report["first_encode_error"]:
        print(f"first encode error: {report['first_encode_error']}")
    split = report["split"]
    print(f"split: train={split['train_rows']} val={split['val_rows']} "
          f"task_groups={split['task_groups']} val_groups={split['val_groups']}")
    print(f"accepted-set re-check: overlap={split['accepted_overlap']} "
          f"canary={split['accepted_canary']}")


def load_parser(config):
    import importlib.util
    vendor = Path(config["agent"]["vendor_dir"])
    parser_path = vendor / "terminus_json_plain_parser.py"
    if not parser_path.exists():
        raise FileNotFoundError(f"{parser_path} is missing; run: python data.py fetch")
    spec = importlib.util.spec_from_file_location("terminus_json_plain_parser", parser_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load parser module from {parser_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TerminusJSONPlainParser()


def cmd_check_format(config, rows):
    """Format check: format spec match, real parser stats, assistant-only labels.

    Pass criteria: every sampled row's first user message carries the current
    Terminus 2 format specification (template text up to the IMPORTANT
    section), the native assistant mask equals an independently derived mask,
    and labels are non--100 exactly on assistant spans.

    Parser statistics are reported, not pass/fail criteria: the corpus was collected
    on-policy, so some assistant turns are ones the real parser rejected and
    the agent recovered from. Whether those rows should train is a user
    decision, surfaced in the report.
    """
    parser = load_parser(config)
    vendor = Path(config["agent"]["vendor_dir"])
    template = (vendor / "terminus-json-plain.txt").read_text(encoding="utf-8")
    marker_a, marker_b = "\x01INSTR\x01", "\x01STATE\x01"
    rendered = template.format(instruction=marker_a, terminal_state=marker_b)
    head, rest = rendered.split(marker_a)
    middle, tail = rest.split(marker_b)
    spec_end = head.find("IMPORTANT:")
    format_spec = head[:spec_end] if spec_end != -1 else head
    tokenizer = load_tokenizer(config)
    kwargs = render_kwargs(config)

    counts = Counter()
    lcp_total = 0
    first_error = None
    examined = 0
    for row in iter_rows(config, rows * 10):
        if examined >= rows:
            break
        messages = row["messages"]
        if schema_problem(messages):
            continue
        examined += 1
        counts["examined"] += 1
        first = messages[0]["content"]
        if first.startswith(format_spec):
            counts["format_spec_match"] += 1
        else:
            counts["format_spec_mismatch"] += 1
        limit = min(len(head), len(first))
        lcp_total += next((i for i in range(limit) if head[i] != first[i]), limit)
        if first.startswith(head) and middle in first and first.endswith(tail):
            counts["full_template_match"] += 1
        input_ids, labels, mask = render_conversation(tokenizer, messages, kwargs)
        independent_ids, independent = independent_mask(tokenizer, messages, kwargs)
        if independent_ids == input_ids and independent == mask:
            counts["mask_match"] += 1
        else:
            counts["mask_mismatch"] += 1
        labeled = sum(1 for value in labels if value != -100)
        if labeled == sum(mask):
            counts["labels_assistant_only"] += 1
        else:
            counts["labels_leak"] += 1
        assistant_turns = [m for m in messages if m["role"] == "assistant"]
        for message in assistant_turns:
            result = parser.parse_response(message["content"])
            if result.error:
                counts["parse_error"] += 1
                if first_error is None:
                    first_error = f"{row['trial_name']}: {result.error}"[:300]
            else:
                counts["parse_ok"] += 1
                if result.warning:
                    counts["parse_warning"] += 1
        final = parser.parse_response(assistant_turns[-1]["content"])
        counts["final_turn_ok" if not final.error else "final_turn_error"] += 1

    print(DIVIDER)
    print(f"Format check report ({examined} rows)")
    print(DIVIDER)
    for reason, count in sorted(counts.items()):
        print(f"{reason}: {count}")
    if examined:
        print(f"mean template common-prefix chars: {lcp_total // examined} of {len(head)}")
    turns = counts["parse_ok"] + counts["parse_error"]
    if turns:
        print(f"turn parse rate with the real Terminus 2 parser: "
              f"{counts['parse_ok']} of {turns} ({100 * counts['parse_ok'] / turns:.1f}%)")
    if first_error:
        print(f"first parse error: {first_error}")
    passed = (examined == rows
              and counts["format_spec_match"] == rows
              and counts["mask_match"] == rows
              and counts["labels_assistant_only"] == rows)
    print(DIVIDER)
    print(f"FORMAT CHECK {'PASS' if passed else 'FAIL'}: {examined} rows rendered, format spec "
          f"matches {counts['format_spec_match']}, mask matches {counts['mask_match']}, "
          f"labels assistant-only {counts['labels_assistant_only']}; parser stats above "
          f"are informational (see docstring)")
    return 0 if passed else 1


def cmd_sample(config, train_rows, eval_rows):
    """Sample disjoint train/eval sets from the data prep accepted pool.

    Confirmed design: 1000 SFT training rows and 1000 held-out eval rows.
    Groups (subset, task) stay on one side so no task leaks across the
    split. Each side only takes rows within its configured token cap
    (sft.train_row_max_tokens / sft.eval_row_max_tokens), which is the
    credit control. Eval is teacher-forced loss of base vs SFT on the
    same rows.
    """
    data_cfg = config["data"]
    sft_cfg = config["sft"]
    pool_path = Path(data_cfg["prepared_dir"]) / "candidates.parquet"
    if not pool_path.exists():
        raise FileNotFoundError(f"{pool_path} is missing; run: python data.py prepare")
    out_dir = Path(sft_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    train_n = train_rows or sft_cfg["train_rows"]
    eval_n = eval_rows or sft_cfg["eval_rows"]
    seed = sft_cfg["seed"]
    caps = {"train": sft_cfg["train_row_max_tokens"], "eval": sft_cfg["eval_row_max_tokens"]}
    patterns = canary_patterns(config)
    benchmark_grams = load_benchmark_ngrams(config)
    ngram_size = config["benchmark"]["leak_ngram"]

    groups = {"train": Counter(), "eval": Counter()}
    total = 0
    for batch in pq.ParquetFile(pool_path).iter_batches(
            batch_size=256, columns=["subset", "task", "trial_name", "num_tokens"]):
        for row in batch.to_pylist():
            total += 1
            for side in ("train", "eval"):
                if row["num_tokens"] <= caps[side]:
                    groups[side][group_key(row)] += 1

    rng = random.Random(seed)
    keys = sorted(set(groups["train"]) | set(groups["eval"]))
    rng.shuffle(keys)
    side_keys = {"train": set(), "eval": set()}
    side_counts = {"train": 0, "eval": 0}
    targets = {"eval": eval_n, "train": train_n}
    for key in keys:
        for side in ("eval", "train"):
            if side_counts[side] < targets[side] and key in groups[side]:
                side_keys[side].add(key)
                side_counts[side] += groups[side][key]
                break

    train_path = out_dir / "train.parquet"
    eval_path = out_dir / "eval.parquet"
    writers = {"train": pq.ParquetWriter(train_path, CANDIDATE_SCHEMA),
               "eval": pq.ParquetWriter(eval_path, CANDIDATE_SCHEMA)}
    stats = {"train": Counter(), "eval": Counter()}
    lengths = {"train": [], "eval": []}
    leak = Counter()
    for batch in pq.ParquetFile(pool_path).iter_batches(batch_size=128):
        rows = batch.to_pylist()
        parts = {"train": [], "eval": []}
        for row in rows:
            key = group_key(row)
            for side in ("train", "eval"):
                if key in side_keys[side] and row["num_tokens"] <= caps[side]:
                    messages = row["messages"]
                    if find_canary(messages, patterns):
                        leak[f"{side}_canary"] += 1
                    if benchmark_overlap(extract_task_text(messages), benchmark_grams, ngram_size):
                        leak[f"{side}_overlap"] += 1
                    stats[side][row["subset"]] += 1
                    lengths[side].append(row["num_tokens"])
                    parts[side].append(row)
                    break
        for side in ("train", "eval"):
            if parts[side]:
                writers[side].write_table(pa.Table.from_pylist(parts[side], schema=CANDIDATE_SCHEMA))
    for writer in writers.values():
        writer.close()

    print(DIVIDER)
    print("SFT sample report")
    print(DIVIDER)
    print(f"accepted pool: {total} rows; caps: train<={caps['train']} eval<={caps['eval']} tokens")
    for side, path in (("train", train_path), ("eval", eval_path)):
        summary = length_summary(lengths[side])
        print(f"{side}: {sum(stats[side].values())} rows {dict(stats[side])} -> {path}")
        print(f"{side} length stats (tokens): min={summary['min']} p50={summary['p50']} "
              f"p90={summary['p90']} max={summary['max']} mean={summary['mean']}")
    print(f"leak re-check on sampled rows: {dict(leak) if leak else 'clean'}")
    ok = (sum(stats["train"].values()) >= train_n
          and sum(stats["eval"].values()) >= eval_n
          and not leak)
    print(DIVIDER)
    print(f"SAMPLE {'OK' if ok else 'CHECK'}: train={sum(stats['train'].values())} "
          f"eval={sum(stats['eval'].values())} disjoint by task group, seed={seed}")
    return 0 if ok else 1


def main():
    # Windows consoles default to cp1252, which cannot encode the dividers.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fetch", "stats", "prepare", "check-format", "sample"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--limit", type=int, default=0, help="scan at most this many rows")
    parser.add_argument("--workers", type=int, default=0, help="override config workers")
    parser.add_argument("--rows", type=int, default=0, help="format check sample size")
    parser.add_argument("--train-rows", type=int, default=0, help="override sft train rows")
    parser.add_argument("--eval-rows", type=int, default=0, help="override sft eval rows")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.command == "fetch":
        cmd_fetch(config)
        return 0
    if args.command == "stats":
        cmd_stats(config, args.limit)
        return 0
    if args.command == "prepare":
        workers = args.workers or config["data"]["workers"]
        return cmd_prepare(config, args.limit, workers)
    if args.command == "sample":
        return cmd_sample(config, args.train_rows, args.eval_rows)
    rows = args.rows or config["format_check"]["sample_rows"]
    return cmd_check_format(config, rows)


if __name__ == "__main__":
    sys.exit(main())
