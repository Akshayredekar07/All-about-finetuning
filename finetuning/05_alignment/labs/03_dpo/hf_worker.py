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


def evaluation_commands(adapter, smoke=False, rows=None, batch_size=4):
    commands = []
    for name in ['base', 'dpo']:
        argv = ['evaluate.py', 'run', '--name', name, '--batch-size', str(batch_size),
                '--limit', str(rows if rows is not None else (4 if smoke else 500))]
        if name == 'dpo':
            argv += ['--adapter', adapter]
        commands.append(argv)
    commands.append(['evaluate.py', 'compare', 'outputs/eval/base_validation.jsonl',
                     'outputs/eval/dpo_validation.jsonl'])
    return commands


def training_command(args):
    argv = ['train_dpo.py']
    if args.smoke:
        argv += ['--max-steps', '2', '--accumulation', '1', '--max-length', '1024']
    if getattr(args, 'max_steps', None) is not None:
        argv += ['--max-steps', str(args.max_steps)]
    if getattr(args, 'learning_rate', None) is not None:
        argv += ['--lr', str(args.learning_rate)]
    return argv


def run_training_workflow(args, run, checkpoint, reload_adapter):
    run(*training_command(args))
    # Persist the trained adapter before reload/evaluation can fail or time out.
    checkpoint()
    reload_adapter()
    if args.stage == 'train-eval':
        for command in evaluation_commands('outputs/dpo/final', args.smoke, getattr(args, 'eval_rows', None), getattr(args, 'eval_batch_size', None) or 4):
            run(*command)


def main():
    if not os.environ.get('HF_JOB_ID'):
        raise SystemExit('GPU stages require HF Jobs')
    import torch
    from huggingface_hub import HfApi, snapshot_download
    if not torch.cuda.is_available():
        raise SystemExit('HF GPU job has no CUDA device')
    print({'gpu': torch.cuda.get_device_name(), 'vram_gib': torch.cuda.get_device_properties(0).total_memory / 2**30}, flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'train', 'train-eval', 'eval'])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--train-prompts', type=int)
    parser.add_argument('--val-prompts', type=int)
    parser.add_argument('--samples', type=int)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--eval-rows', type=int)
    parser.add_argument('--eval-batch-size', type=int)
    parser.add_argument('--data-revision')
    parser.add_argument('--adapter-revision')
    parser.add_argument('--adapter-run')
    args = parser.parse_args()
    config = json.loads(Path('hf_jobs.json').read_text())
    api = HfApi()
    run_id = os.environ['HF_JOB_ID']

    def run(*argv):
        command = [sys.executable, '-u', *argv]
        with Path('outputs/workflow.log').open('a', encoding='utf-8') as transcript:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding='utf-8', errors='replace') as process:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    transcript.write(line)
                    transcript.flush()
                result = process.wait()
            if result:
                raise subprocess.CalledProcessError(result, command)

    def checkpoint():
        api.upload_folder(repo_id=config['runs_repo'], folder_path='outputs',
                          path_in_repo=f'runs/{run_id}/outputs')
        print('Training artifacts uploaded before evaluation.', flush=True)

    def reload_adapter():
        from common import MODEL, load_model
        model, _ = load_model(MODEL, 'outputs/dpo/final')
        print('Adapter reload passed', flush=True)
        print(f'RELOAD_PEAK_VRAM_GIB={torch.cuda.max_memory_allocated() / 2**30:.3f}', flush=True)
        del model
        torch.cuda.empty_cache()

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
        elif args.stage in {'train', 'train-eval'}:
            snapshot_download(config['data_repo'], repo_type='dataset', revision=args.data_revision, local_dir='data')
            run_training_workflow(args, run, checkpoint, reload_adapter)
        else:
            snapshot_download(config['runs_repo'], revision=args.adapter_revision, allow_patterns=[f'runs/{args.adapter_run}/outputs/dpo/final/*'], local_dir='downloaded')
            adapter = f'downloaded/runs/{args.adapter_run}/outputs/dpo/final'
            for command in evaluation_commands(adapter, args.smoke, args.eval_rows, args.eval_batch_size or 4):
                run(*command)
    finally:
        # Best effort on Python failures; a hard timeout can prevent this upload.
        if Path('outputs').exists():
            api.upload_folder(repo_id=config['runs_repo'], folder_path='outputs', path_in_repo=f'runs/{run_id}/outputs')


if __name__ == '__main__':
    main()
