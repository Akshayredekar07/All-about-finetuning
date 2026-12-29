"""Budgeted HF Jobs launcher, adapted from terminal_sft. Dry-run by default."""
import argparse
import json
import math
import re
import shlex
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEDGER = ROOT / 'data' / 'hf_spend.json'
SOURCE_DATASET = 'Salesforce/xlam-function-calling-60k'


def check_source_access(api, token=True):
    print(f'Checking dataset access: https://huggingface.co/datasets/{SOURCE_DATASET}', flush=True)
    api.auth_check(repo_id=SOURCE_DATASET, repo_type='dataset', token=token)
    print('Dataset access check passed.', flush=True)


def build_command(config, args):
    if not re.fullmatch(r'[0-9a-f]{40}', args.revision or ''):
        raise ValueError('--revision must be a pushed 40-character Git commit SHA')
    for name in ('data_revision', 'adapter_revision'):
        value = getattr(args, name)
        if value and not re.fullmatch(r'[0-9a-f]{40}', value):
            raise ValueError(f'--{name.replace("_", "-")} must be a Hub commit SHA')
    if args.stage in {'train', 'train-eval'} and not args.data_revision:
        raise ValueError('train/train-eval needs --data-revision from the prepare job')
    if args.stage == 'eval' and (not args.adapter_revision or not args.adapter_run):
        raise ValueError('eval needs --adapter-revision and --adapter-run')
    argv = ['python', '-u', 'hf_worker.py', args.stage]
    if args.smoke:
        argv.append('--smoke')
    for key in ('data_revision', 'adapter_revision', 'adapter_run'):
        if getattr(args, key):
            argv += ['--' + key.replace('_', '-'), getattr(args, key)]
    for key in ('train_prompts', 'val_prompts', 'samples'):
        value = getattr(args, key, None)
        if value is not None:
            if args.stage != 'prepare' or value <= 0:
                raise ValueError(f'--{key.replace("_", "-")} requires prepare and a positive integer')
            argv += ['--' + key.replace('_', '-'), str(value)]
    for key, stages in (("max_steps", {"train", "train-eval"}),
                        ("learning_rate", {"train", "train-eval"}),
                        ("eval_rows", {"eval", "train-eval"}),
                        ("eval_batch_size", {"eval", "train-eval"})):
        value = getattr(args, key, None)
        if value is not None:
            if args.stage not in stages or value <= 0 or not math.isfinite(value):
                raise ValueError(f"--{key.replace('_', '-')} requires a compatible stage and positive finite value")
            if args.smoke and key in {"max_steps", "eval_rows"}:
                raise ValueError("use a regular bounded job instead of overriding smoke sizes")
            argv += ["--" + key.replace("_", "-"), str(value)]
    script = '\n'.join([
        'set -eu',
        'if ! command -v git >/dev/null 2>&1 || ! command -v gcc >/dev/null 2>&1; then',
        '  apt-get update -qq',
        '  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends git build-essential',
        'fi',
        'export CC="$(command -v gcc)"',
        '"$CC" --version | head -n 1',
        'git clone --quiet ' + shlex.quote(config['git_repo']) + ' /work/repo',
        'cd /work/repo',
        'git checkout --quiet ' + shlex.quote(args.revision),
        'cd ' + shlex.quote(config['project_path']),
        'pip install -q -r requirements.txt',
        shlex.join(['python', '-c', "from triton.runtime import driver; print('Triton CUDA device:', driver.active.get_current_device())"]),
        shlex.join(argv),
    ])
    return ['bash', '-lc', script]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'train', 'train-eval', 'eval', 'status', 'check-access'])
    parser.add_argument('--config', default=str(ROOT / 'hf_jobs.json'))
    parser.add_argument('--revision')
    parser.add_argument('--data-revision')
    parser.add_argument('--adapter-revision')
    parser.add_argument('--adapter-run')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--train-prompts', type=int)
    parser.add_argument('--val-prompts', type=int)
    parser.add_argument('--samples', type=int)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--eval-rows', type=int)
    parser.add_argument('--eval-batch-size', type=int)
    parser.add_argument('--timeout', type=int, help='job timeout in seconds; reservation uses this value')
    parser.add_argument('--submit', action='store_true', help='actually submit; default only prints plan')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.stage == 'status':
        print(LEDGER.read_text() if LEDGER.exists() else 'No reservations')
        return
    if args.stage == 'check-access':
        from huggingface_hub import HfApi
        check_source_access(HfApi())
        return
    command = build_command(config, args)
    timeout = args.timeout if args.timeout is not None else config['timeout_seconds']
    if not isinstance(timeout, int) or timeout <= 0:
        raise ValueError('timeout_seconds must be a positive integer')
    print(command[2], flush=True)
    if not args.submit:
        print(f'DRY RUN: {config["flavor"]}, hard timeout {timeout}s. Nothing submitted.')
        return
    marker = ROOT / 'outputs' / 'cpu-smoke' / 'passed.json'
    if not marker.exists() or not json.loads(marker.read_text()).get('passed'):
        raise ValueError('run cpu_smoke.py successfully before submitting GPU jobs')
    if not config['flavor'].startswith(('a10g-', 'a100', 'l4', 't4-', 'h200', 'rtx-')):
        raise ValueError('choose an HF GPU flavor')
    from huggingface_hub import HfApi, get_token
    token = get_token()
    if not token:
        raise ValueError('authenticate with hf auth login; never put tokens in config')
    api = HfApi()
    if args.stage in {'prepare', 'eval', 'train-eval'}:
        check_source_access(api, token=token)
    if not args.smoke:
        # A completed GPU training smoke is required before any full stage.
        ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
        smoke_ok = any(j.get('stage') == 'train' and j.get('smoke') and j.get('job_id') and str(api.inspect_job(job_id=j['job_id'], namespace=config['namespace']).status.stage) == 'COMPLETED' for j in ledger)
        if not smoke_ok:
            raise ValueError('complete an HF --smoke train job before full stages')
    with urllib.request.urlopen('https://huggingface.co/api/jobs/hardware', timeout=30) as response:
        hardware = json.load(response)
    matches = [h for h in hardware if h['name'] == config['flavor'] and h.get('unitLabel') == 'minute']
    if len(matches) != 1:
        raise ValueError('cannot determine live per-minute price; refusing submission')
    rate = float(matches[0]['unitCostUSD']) * 60
    # Round up minutes conservatively; reservations are never auto-released.
    reserve = rate * math.ceil(timeout / 60) / 60
    budget = float(config['budget_usd'])
    if not all(math.isfinite(v) and v > 0 for v in (rate, reserve, budget)):
        raise ValueError('set a positive finite budget_usd in hf_jobs.json before submission')
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    lock = LEDGER.with_suffix('.lock')
    lock.open('x').close()
    try:
        ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
        total = sum(j['reserved_usd'] for j in ledger)
        if total + reserve > budget:
            raise ValueError(f'budget exceeded: reserved ${total:.2f} + ${reserve:.2f} > ${budget:.2f}')
        api.create_repo(config['runs_repo'], private=True, exist_ok=True)
        if not api.repo_info(config['runs_repo']).private:
            raise ValueError('runs_repo must be private')
        entry = dict(stage=args.stage, smoke=args.smoke, revision=args.revision, data_revision=args.data_revision, adapter_revision=args.adapter_revision, flavor=config['flavor'], timeout_seconds=timeout, reserved_usd=reserve, submitted_at=time.time(), status='submission_pending')
        ledger.append(entry)
        LEDGER.write_text(json.dumps(ledger, indent=2), encoding='utf-8')
        # An uncertain submission keeps its reservation; do not blindly retry.
        job = api.run_job(image=config['image'], command=command, flavor=config['flavor'], timeout=f'{timeout}s', namespace=config['namespace'], secrets={'HF_TOKEN': token}, env={'USE_HUB_KERNELS': 'NO', 'PYTHONUNBUFFERED': '1'}, name='dpo-' + args.stage + ('-smoke' if args.smoke else ''))
        entry.update(job_id=job.id, status='submitted')
        LEDGER.write_text(json.dumps(ledger, indent=2), encoding='utf-8')
        print(f'{job.url}\nReserved ${reserve:.2f}; cumulative ${total + reserve:.2f} / ${budget:.2f}')
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
