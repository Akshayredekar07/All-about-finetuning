"""HF Jobs stage worker. Never run GPU stages outside HF Jobs."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def preparation_command(args):
    defaults = (8, 4, 2) if args.smoke else (1000, 200, 8)
    command = ['prepare.py']
    for key, default in zip(('train_prompts', 'val_prompts', 'samples'), defaults):
        value = getattr(args, key, None)
        value = default if value is None else value
        if value <= 0:
            raise ValueError(f'{key} must be positive')
        command += ['--' + key.replace('_', '-'), str(value)]
    return command


def main():
    if not os.environ.get('HF_JOB_ID'):
        raise SystemExit('GPU stages require HF Jobs')
    import torch
    from huggingface_hub import HfApi, snapshot_download
    if not torch.cuda.is_available():
        raise SystemExit('HF GPU job has no CUDA device')
    print({'gpu': torch.cuda.get_device_name(), 'vram_gib': torch.cuda.get_device_properties(0).total_memory / 2**30}, flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'train', 'eval'])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--train-prompts', type=int)
    parser.add_argument('--val-prompts', type=int)
    parser.add_argument('--samples', type=int)
    parser.add_argument('--data-revision')
    parser.add_argument('--adapter-revision')
    parser.add_argument('--adapter-run')
    args = parser.parse_args()
    config = json.loads(Path('hf_jobs.json').read_text())
    api = HfApi()
    run_id = os.environ['HF_JOB_ID']

    def run(*argv):
        subprocess.run([sys.executable, *argv], check=True)

    Path('outputs').mkdir(exist_ok=True)
    Path('outputs/job.json').write_text(json.dumps({'job_id': run_id, 'arguments': vars(args), 'config': config}, indent=2))
    try:
        if args.stage == 'prepare':
            run(*preparation_command(args))
            api.create_repo(config['data_repo'], repo_type='dataset', private=True, exist_ok=True)
            if not api.repo_info(config['data_repo'], repo_type='dataset').private:
                raise RuntimeError('data repo must be private')
            commit = api.upload_folder(repo_id=config['data_repo'], repo_type='dataset', folder_path='data')
            print(f'DATA_REVISION={commit.oid}', flush=True)
        elif args.stage == 'train':
            snapshot_download(config['data_repo'], repo_type='dataset', revision=args.data_revision, local_dir='data')
            argv = ['train_dpo.py']
            if args.smoke:
                argv += ['--max-steps', '2', '--accumulation', '1', '--max-length', '1024']
            run(*argv)
            # Prove the actual Qwen adapter reloads before promoting a smoke run.
            from common import MODEL, load_model
            model, _ = load_model(MODEL, 'outputs/dpo/final')
            print('Adapter reload passed', flush=True)
            print(f'RELOAD_PEAK_VRAM_GIB={torch.cuda.max_memory_allocated() / 2**30:.3f}', flush=True)
            del model
        else:
            snapshot_download(config['runs_repo'], revision=args.adapter_revision, allow_patterns=[f'runs/{args.adapter_run}/outputs/dpo/final/*'], local_dir='downloaded')
            adapter = f'downloaded/runs/{args.adapter_run}/outputs/dpo/final'
            for name in ['base', 'dpo']:
                argv = ['evaluate.py', 'run', '--name', name, '--batch-size', '1', '--limit', '4' if args.smoke else '500']
                if name == 'dpo':
                    argv += ['--adapter', adapter]
                run(*argv)
            run('evaluate.py', 'compare', 'outputs/eval/base_validation.jsonl', 'outputs/eval/dpo_validation.jsonl')
    finally:
        # Best effort on Python failures; a hard timeout can prevent this upload.
        if Path('outputs').exists():
            api.upload_folder(repo_id=config['runs_repo'], folder_path='outputs', path_in_repo=f'runs/{run_id}/outputs')


if __name__ == '__main__':
    main()
