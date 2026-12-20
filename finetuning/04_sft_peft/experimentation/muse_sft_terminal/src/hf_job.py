# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.8.0", "transformers==5.27.1", "trl==1.20.0",
#   "peft==0.22.0", "datasets==5.2.0", "accelerate==1.16.0",
#   "bitsandbytes==0.51.0", "huggingface_hub==2.8.0", "pyyaml==6.0.5",
# ]
# ///
"""Bundled HF runner. CPU validation is a separate bundle with CPU-only torch."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

SOURCES = {}  # filled by build_hf_job.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['cpu','smoke','full'],default='cpu')
    ap.add_argument('--repo_id',default='akshayredekar77/muse-glimmer-terminal-sft-runs')
    ap.add_argument('--train',type=int,default=1000)
    ap.add_argument('--val',type=int,default=200)
    ap.add_argument('--scan_limit',type=int,default=50000)
    ap.add_argument('--max_length',type=int,default=4096)
    ap.add_argument('--skip_eval',action='store_true',help='Compatibility flag: eval always runs separately')
    args=ap.parse_args()
    if not SOURCES or not os.environ.get('HF_JOB_ID'):
        ap.error('Build the bundle and run it using HF Jobs')
    if not os.environ.get('HF_TOKEN'):
        ap.error('Forward HF_TOKEN using --secrets HF_TOKEN')
    from huggingface_hub import HfApi
    import torch
    if args.stage=='cpu' and torch.cuda.is_available():
        raise RuntimeError('CPU stage refuses a GPU environment')
    if args.stage!='cpu' and not torch.cuda.is_available():
        raise RuntimeError('Training requires CUDA')
    api=HfApi(); api.create_repo(args.repo_id,repo_type='model',private=True,exist_ok=True)
    if not api.model_info(args.repo_id).private:
        raise RuntimeError('Run archive must be private')
    work=Path('/tmp/muse_sft_terminal'); work.mkdir(parents=True,exist_ok=True); os.chdir(work)
    for name,source in SOURCES.items():
        Path(name).write_text(source,encoding='utf-8')
    Path('logs').mkdir(exist_ok=True)
    prefix=f"runs/{args.stage}-{os.environ['HF_JOB_ID']}"
    status={'status':'running','args':vars(args),'job_id':os.environ['HF_JOB_ID']}
    def upload():
        for folder in ('logs','data','outputs'):
            if Path(folder).exists():
                api.upload_folder(repo_id=args.repo_id,folder_path=folder,path_in_repo=f'{prefix}/{folder}',
                    ignore_patterns=['**/checkpoint-*/**'],commit_message=f'{prefix}: {folder}')
    def run(name,*command):
        with open(f'logs/{name}.txt','w',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u',*command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,encoding='utf-8',errors='replace')
            for line in proc.stdout:
                print(line,end='',flush=True); log.write(line); log.flush()
            code=proc.wait()
        upload()
        if code:
            raise RuntimeError(f'{name} failed with exit {code}')
    print(f'Artifacts: https://huggingface.co/{args.repo_id}/tree/main/{prefix}',flush=True)
    try:
        if args.stage=='cpu':
            run('cpu_check','cpu_check.py','--remote-sample')
        else:
            smoke=args.stage=='smoke'
            run('prepare','prep_data.py','--train',str(64 if smoke else args.train),
                '--val',str(16 if smoke else args.val),'--scan_limit',str(args.scan_limit),
                '--max_length',str(args.max_length))
            run('leak_check','leak_check.py','--train','data/train.jsonl','--val','data/val.jsonl',
                '--eval_tasks','data/eval_tasks.json')
            run('render','train_lora.py','--render-only','--max_length',str(args.max_length))
            command=['train_lora.py','--max_length',str(args.max_length)]
            if smoke: command.append('--smoke')
            run('train',*command)
        status['status']='completed'
    except BaseException:
        status['status']='failed'; Path('logs/failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    finally:
        Path('logs/job_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
        upload()


if __name__=='__main__':
    main()
