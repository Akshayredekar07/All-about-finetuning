"""Bounded streaming preparation. Filters length before writing; splits by task.

The public corpus has no per-row success metadata. `curated` records that
limitation explicitly; `strict` rejects rows without a positive success signal.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from runtime import config, tokenizer, encode, verify_mask, benchmark, load_eval, digest
from leak_check import CANARY_PATTERNS, word_set, jaccard, extract_task_text


def success(row):
    for container in (row, row.get('metadata'), row.get('verifier_result')):
        if not isinstance(container, dict):
            continue
        for key in ('success', 'passed', 'resolved', 'reward'):
            value = container.get(key)
            if value is None:
                continue
            if isinstance(value, bool):
                return value
            if isinstance(value, (float, int)):
                return value > 0
            if str(value).lower() in ('true', 'success', 'passed', '1'):
                return True
            if str(value).lower() in ('false', 'failed', 'failure', '0'):
                return False
    return None


def extract_messages_from_row(row):
    raw = next((row[k] for k in ('messages', 'conversations', 'trajectory', 'turns') if row.get(k)), None)
    if not isinstance(raw, list):
        return None
    out = []
    aliases = {'human': 'user', 'ai': 'assistant', 'bot': 'assistant',
               'observation': 'user', 'environment': 'user', 'tool': 'user', 'function': 'user'}
    for msg in raw:
        if not isinstance(msg, dict):
            return None
        role = msg.get('role', msg.get('from', '')).lower()
        role = aliases.get(role, role)
        content = msg.get('content', msg.get('value', ''))
        if not isinstance(content, str):
            return None  # reject unsupported structured/tool-call schemas, never stringify them
        if msg.get('tool_calls'):
            return None
        if role not in ('system', 'user', 'assistant') or not content.strip():
            return None
        out.append({'role': role, 'content': content.strip()})
    # Preserve short shell commands and the source system instructions.
    non_system = [m for m in out if m['role'] != 'system']
    if not non_system or non_system[0]['role'] != 'user' or non_system[-1]['role'] != 'assistant':
        return None
    if not any(m['role'] == 'assistant' for m in out):
        return None
    return out


def task_key(messages):
    task = next(m['content'] for m in messages if m['role'] == 'user')
    return hashlib.sha256(' '.join(task.lower().split()).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config')
    ap.add_argument('--train', type=int, default=1000)
    ap.add_argument('--val', type=int, default=200)
    ap.add_argument('--out_dir', default='data')
    ap.add_argument('--max_length', type=int)
    ap.add_argument('--scan_limit', type=int)
    ap.add_argument('--eval_tasks')
    ap.add_argument('--success_policy', choices=['curated', 'strict'])
    args = ap.parse_args()
    if args.train < 1 or args.val < 1:
        ap.error('--train and --val must be positive')
    cfg = config(args.config)
    spec = cfg['data']
    limit = args.scan_limit or spec['scan_limit']
    max_length = args.max_length or cfg['training']['max_length']
    policy = args.success_policy or spec['success_policy']
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    eval_path = Path(args.eval_tasks) if args.eval_tasks else out / 'eval_tasks.json'
    eval_rows = load_eval(eval_path) if args.eval_tasks else benchmark(cfg, eval_path)
    eval_words = [word_set(extract_task_text(r)) for r in load_eval(eval_path)]
    tok = tokenizer(cfg)
    from datasets import load_dataset
    ds = load_dataset(spec['dataset'], name=spec['subset'], revision=spec['revision'],
                      split='train', streaming=True)
    ds = ds.shuffle(seed=cfg['training']['seed'], buffer_size=min(256, limit))
    counts = Counter(); groups = {'train': [], 'val': []}; seen = set()
    task_words = {'train': [], 'val': []}
    for raw in ds:
        counts['scanned'] += 1
        good = success(raw)
        messages = extract_messages_from_row(raw)
        reason = None
        if good is False or (good is None and policy == 'strict'):
            reason = 'failed_or_unknown_success'
        elif not messages:
            reason = 'schema'
        elif any(p.search(m['content']) for p in CANARY_PATTERNS for m in messages):
            reason = 'canary'
        if reason:
            counts[reason] += 1
        else:
            key = task_key(messages)
            words = word_set(next(m['content'] for m in messages if m['role'] == 'user'))
            split = 'val' if int(key[:8], 16) % 10 == 0 else 'train'
            capacity = args.val if split == 'val' else args.train
            other = 'train' if split == 'val' else 'val'
            if key in seen:
                counts['duplicate_task'] += 1
            elif any(jaccard(words, w) >= 0.85 for w in eval_words + task_words[other]):
                counts['task_overlap'] += 1
            elif len(groups[split]) < capacity:
                if messages[0]['role'] != 'system':
                    messages.insert(0, {'role': 'system', 'content': spec['system_prompt']})
                else:
                    messages[0]['content'] += '\nReasoning strength: medium.'
                enc = encode(tok, messages)
                verify_mask(enc, tok)
                if len(enc['input_ids']) > max_length:
                    counts['over_length'] += 1
                else:
                    seen.add(key); task_words[split].append(words)
                    groups[split].append({'messages': messages, 'task_id': key,
                        'source': spec['dataset'], 'success_verified': good is True,
                        'num_tokens': len(enc['input_ids'])})
                    counts['accepted_unknown_success' if good is None else 'accepted_verified_success'] += 1
        if counts['scanned'] % 100 == 0:
            print(dict(counts), {k: len(v) for k, v in groups.items()}, flush=True)
        if all(len(groups[k]) >= n for k, n in [('train', args.train), ('val', args.val)]):
            break
        if counts['scanned'] >= limit:
            break
    if len(groups['train']) != args.train or len(groups['val']) != args.val:
        raise ValueError(f'Not enough usable data within {limit} rows: '
                         f'{ {k: len(v) for k,v in groups.items()} }; filters={dict(counts)}')
    for split, rows in groups.items():
        (out / f'{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    summary = {'config': cfg, 'filters': dict(counts), 'success_policy': policy,
        'train_rows': len(groups['train']), 'val_rows': len(groups['val']),
        'hashes': {name: digest(out / name) for name in ('train.jsonl', 'val.jsonl')},
        'eval_tasks_sha256': digest(eval_path), 'eval_task_count': len(eval_rows)}
    (out / 'data_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
