"""Shared deterministic configuration and tokenizer checks. No model weights."""
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / 'train_config.yaml'
if not DEFAULT_CONFIG.exists():
    DEFAULT_CONFIG = ROOT.parent / 'configs/train_config.yaml'


def config(path=None):
    return yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding='utf-8-sig'))


def tokenizer(cfg):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg['model']['name'], revision=cfg['model']['revision'])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if not tok.chat_template or 'generation' not in tok.chat_template:
        raise RuntimeError('Pinned native template lacks assistant generation markers')
    return tok


def encode(tok, messages):
    return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
        return_dict=True, return_assistant_tokens_mask=True,
        current_date='2026-12-20', reasoning_effort='medium')


def verify_mask(encoded, tok):
    ids = encoded['input_ids']
    mask = encoded.get('assistant_masks')
    if mask is None or len(mask) != len(ids) or not any(mask) or all(mask):
        raise ValueError('Expected both supervised and masked tokens of equal length')
    eot = tok.convert_tokens_to_ids('<|eot|>')
    if eot == tok.unk_token_id or not any(t == eot and m for t, m in zip(ids, mask)):
        raise ValueError('Assistant end-of-turn token is not supervised')
    return {'tokens': len(ids), 'supervised_tokens': sum(mask)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_eval(path):
    p = Path(path)
    rows = ([json.loads(l) for l in p.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
            if p.suffix == '.jsonl' else json.loads(p.read_text(encoding='utf-8-sig')))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Evaluation manifest must be a non-empty list')
    for r in rows:
        text = r.get('instruction') or r.get('description') or r.get('prompt')
        if not text:
            text = next((m.get('content') for m in r.get('messages', []) if m.get('role') == 'user'), None)
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Every evaluation task needs a non-empty instruction')
        r['messages'] = [{'role': 'user', 'content': text}]
    return rows


def benchmark(cfg, output):
    """Download only public task instructions at a fixed git commit; never train on them."""
    import io
    import urllib.request
    import zipfile
    ref = cfg['benchmark']
    url = f"https://codeload.github.com/{ref['repo']}/zip/{ref['revision']}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    rows = []
    for name in sorted(archive.namelist()):
        if name.endswith('/instruction.md'):
            text = archive.read(name).decode('utf-8').strip()
            rows.append({'task_id': name.split('/')[-2], 'instruction': text})
    if not rows:
        raise ValueError('No benchmark instructions found')
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(rows, indent=2), encoding='utf-8')
    return rows
