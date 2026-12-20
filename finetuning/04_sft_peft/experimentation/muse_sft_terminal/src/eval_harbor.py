"""Evaluate distinct served base/SFT IDs through Harbor on a Docker host.

Serve the adapter yourself, then pass --sft_model sft (the served adapter ID).
A local adapter path alone cannot select a model on a remote inference server.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
from stats import wilson

MODEL='meta-models/Muse-Glimmer-1.5-30B'


def command(model, endpoint, dataset, output, limit, max_turns, effort):
    cmd=['harbor','run','-d',dataset,'-a','terminus-2','-m',f'openai/{model}',
        '--ak',f'api_base={endpoint}','--ak',f'max_turns={max_turns}',
        '--ak',f'reasoning_effort={effort}','--jobs-dir',str(output),
        '--job-name','evaluation','--n-concurrent','4']
    if limit>0:
        cmd.extend(['--n-tasks',str(limit)])
    return cmd


def parse_results(output):
    trials=[]
    for path in sorted(Path(output).rglob('result.json')):
        raw=json.loads(path.read_text(encoding='utf-8'))
        # Harbor trial result schema; aggregate job results are not trial outcomes.
        if 'task_name' not in raw:
            continue
        if raw.get('exception_info'):
            raise RuntimeError(f'Trial infrastructure error: {path}')
        rewards=(raw.get('verifier_result') or {}).get('rewards')
        if not isinstance(rewards,dict) or not isinstance(rewards.get('reward'),(int,float)):
            raise RuntimeError(f'Missing verifier reward: {path}')
        trials.append({'task_id':raw['task_name'],'passed':rewards['reward']>0})
    if not trials:
        raise RuntimeError('No recognized Harbor trial results; refusing to report a zero-task score')
    ids=[t['task_id'] for t in trials]
    if len(ids)!=len(set(ids)):
        raise RuntimeError('Repeated task IDs need an explicit repeat aggregation protocol')
    return trials


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['base','sft'])
    ap.add_argument('--all',action='store_true')
    ap.add_argument('--base_model',default=MODEL)
    ap.add_argument('--sft_model',help='Adapter ID exposed by the inference server')
    ap.add_argument('--endpoint',default='http://localhost:8000/v1')
    ap.add_argument('--sft_endpoint')
    ap.add_argument('--dataset',default='terminal-bench@2.0')
    ap.add_argument('--out_dir',default='results')
    ap.add_argument('--limit',type=int,default=-1)
    ap.add_argument('--max_turns',type=int,default=30)
    ap.add_argument('--reasoning_effort',default='medium')
    ap.add_argument('--timeout',type=int,default=3600)
    args=ap.parse_args()
    if not args.all and not args.mode: ap.error('Pass --mode or --all')
    if (args.all or args.mode=='sft') and not args.sft_model: ap.error('Pass --sft_model SERVED_ID')
    sft_endpoint=args.sft_endpoint or args.endpoint
    if args.all and args.base_model==args.sft_model and args.endpoint==sft_endpoint:
        ap.error('Base and SFT must use distinct served IDs or endpoints')
    subprocess.run(['docker','info'],stdout=subprocess.DEVNULL,check=True)
    summary={}; predictions={}
    for mode in (['base','sft'] if args.all else [args.mode]):
        model=args.base_model if mode=='base' else args.sft_model
        endpoint=args.endpoint if mode=='base' else sft_endpoint
        request=urllib.request.Request(endpoint.rstrip('/')+'/models')
        if os.environ.get('OPENAI_API_KEY'):
            request.add_header('Authorization','Bearer '+os.environ['OPENAI_API_KEY'])
        with urllib.request.urlopen(request,timeout=15) as response:
            served={m['id'] for m in json.load(response)['data']}
        if model not in served: raise RuntimeError(f'{model} is not served: {served}')
        output=Path(args.out_dir)/mode
        if output.exists() and any(output.iterdir()):
            raise RuntimeError(f'Use a fresh output directory: {output}')
        output.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ);env.setdefault('OPENAI_API_KEY','EMPTY');env['OPENAI_BASE_URL']=endpoint
        started=time.monotonic()
        subprocess.run(command(model,endpoint,args.dataset,output,args.limit,args.max_turns,
            args.reasoning_effort),env=env,timeout=args.timeout,check=True)
        rows=parse_results(output); n=len(rows); k=sum(r['passed'] for r in rows)
        summary[mode]={'model':model,'endpoint':endpoint,'n':n,'passed':k,
            'accuracy':k/n,'wilson':wilson(k,n),'elapsed_seconds':time.monotonic()-started}
        predictions[mode]={r['task_id']:r['passed'] for r in rows}
        (Path(args.out_dir)/f'preds_{mode}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    if args.all and predictions['base'].keys()!=predictions['sft'].keys():
        raise RuntimeError('Paired evaluation requires identical task sets')
    (Path(args.out_dir)/'eval_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
