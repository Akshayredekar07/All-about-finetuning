"""CPU checks. Default is local/synthetic: never downloads the training dataset.

--remote-sample adds a bounded streaming dataset check, for HF CPU Jobs only.
No pretrained model weights are loaded; the trainer check uses a tiny random model.
"""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from runtime import config, tokenizer, encode, verify_mask


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--remote-sample',action='store_true')
    args=ap.parse_args()
    root=Path(__file__).resolve().parent
    report={'device':'cpu','pretrained_weights_downloaded':False,'dataset_downloaded_locally':False,'model_assets_downloaded_locally':False,'checks':[]}
    def passed(name):
        report['checks'].append(name); print('PASS:',name,flush=True)
    for file in root.glob('*.py'):
        ast.parse(file.read_text(encoding='utf-8-sig'),filename=str(file))
    passed('all Python sources parse')
    subprocess.run([sys.executable,str(root/'stats.py')],check=True)
    passed('statistical self-test')
    import torch
    if torch.cuda.is_available():
        raise RuntimeError('CPU validation refuses a CUDA environment')
    cfg=config()
    if args.remote_sample:
        if not __import__('os').environ.get('HF_JOB_ID'):
            raise RuntimeError('--remote-sample is restricted to HF Jobs')
        from transformers import AutoConfig, AutoModelForImageTextToText
        model_cfg=AutoConfig.from_pretrained(cfg['model']['name'],revision=cfg['model']['revision'])
        if type(model_cfg) not in AutoModelForImageTextToText._model_mapping:
            raise AssertionError('Installed Transformers does not support the checkpoint architecture')
        passed('pinned model config recognized by multimodal auto-loader; no weights loaded')
        tok=tokenizer(cfg)
    else:
        # Build a tokenizer entirely in RAM: no Hub calls or downloaded model assets.
        from tokenizers import Tokenizer,models,pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        words=['<unk>','<pad>','<eos>','<bos>','<|eot|>','pwd','ls',
               'USER_SENTINEL_7381:','OBSERVATION_SENTINEL_9248:','autonomous','agent']
        backend=Tokenizer(models.WordLevel({w:i for i,w in enumerate(words)},unk_token='<unk>'))
        backend.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
        tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='<unk>',
            pad_token='<pad>',eos_token='<eos>',bos_token='<bos>')
        tok.chat_template = '{{ bos_token }} {% for message in messages %}{% if message.role == "assistant" %}{% generation %}{{ message.content }} {{ "<|eot|>" }} {% endgeneration %}{% else %}{{ message.content }} {{ "<|eot|>" }} {% endif %}{% endfor %}'
        passed('synthetic tokenizer created in memory; zero model/dataset Hub downloads')
    from prep_data import extract_messages_from_row,success,task_key
    examples=[{'role':'system','content':cfg['data']['system_prompt']},
              {'role':'user','content':'USER_SENTINEL_7381: show the current directory.'},
              {'role':'assistant','content':'pwd'},
              {'role':'user','content':'OBSERVATION_SENTINEL_9248: /workspace'},
              {'role':'assistant','content':'ls'}]
    encoded=encode(tok,examples); verify_mask(encoded,tok)
    trained=tok.decode([t for t,m in zip(encoded['input_ids'],encoded['assistant_masks']) if m])
    assert 'pwd' in trained and 'ls' in trained
    assert 'USER_SENTINEL' not in trained and 'OBSERVATION_SENTINEL' not in trained
    assert 'autonomous agent' not in trained
    assert extract_messages_from_row({'conversations':examples})[-1]['content']=='ls'
    assert success({'success':False}) is False and success({'reward':1}) is True
    assert success({}) is None
    assert task_key(examples)==task_key(examples[:-1]+[{'role':'assistant','content':'whoami'}])
    passed(('native' if args.remote_sample else 'synthetic')+' multi-turn masks exclude user/system/observations and retain short commands')
    from train_lora import prepare_rows,render_check
    prepared=prepare_rows([{'messages':examples}],tok,4096)
    try:
        prepare_rows([{'messages':examples}],tok,4)
    except ValueError:
        pass
    else:
        raise AssertionError('Oversized data accepted')
    passed('training preprocessing refuses truncation')
    from datasets import Dataset
    from transformers import GPT2Config,GPT2LMHeadModel
    from peft import LoraConfig
    from trl import SFTConfig,SFTTrainer
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        render_check(prepared,tok,temp/'render.txt')
        # Tiny random model tests the trainer/PEFT/collator APIs on CPU only.
        model=GPT2LMHeadModel(GPT2Config(vocab_size=len(tok),n_embd=16,n_layer=1,n_head=2,
            n_positions=64,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id))
        tiny={'input_ids':[1,2,3,4,5,6,7,8], 'assistant_masks':[0,0,0,0,1,1,1,1]}
        options=SFTConfig(output_dir=str(temp/'tiny'),use_cpu=True,bf16=False,fp16=False,
            max_steps=1,per_device_train_batch_size=1,gradient_accumulation_steps=1,
            max_length=64,assistant_only_loss=True,gradient_checkpointing=False,
            save_strategy='no',report_to='none',warmup_steps=0.05)
        trainer=SFTTrainer(model=model,args=options,processing_class=tok,
            train_dataset=Dataset.from_list([tiny]),
            peft_config=LoraConfig(r=2,lora_alpha=4,target_modules=['c_attn'],task_type='CAUSAL_LM'))
        batch=trainer.data_collator([trainer.train_dataset[0]])
        assert batch['labels'][0].tolist()==[-100]*4+[5,6,7,8]
        trainer.train(); trainer.save_model(str(temp/'adapter'))
        assert (temp/'adapter/adapter_config.json').exists()
        passed('real TRL collator labels, PEFT, one CPU optimizer step and adapter save on tiny random model')
        def write(name,rows):
            p=temp/name; p.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8'); return str(p)
        train=write('train.jsonl',[{'task_id':'a','messages':examples}])
        val=write('val.jsonl',[{'task_id':'b','messages':[{'role':'user','content':'Compute the mean of a numeric csv column'}]}])
        evaluation=write('eval.jsonl',[{'task_id':'c','instruction':'Install a C compiler and compile a hello world program'}])
        cmd=[sys.executable,str(root/'leak_check.py'),'--train',train,'--val',val,'--eval_tasks',evaluation]
        subprocess.run(cmd,check=True)
        write('eval.jsonl',[{'task_id':'c','instruction':examples[1]['content']}])
        assert subprocess.run(cmd).returncode!=0
        write('train.jsonl',[])
        assert subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0
        passed('leak gate passes clean data and rejects benchmark overlap and empty training')
    from eval_harbor import command,parse_results
    assert 'openai/base' in command('base','http://base/v1','terminal-bench@2.0','out',3,30,'medium')
    assert 'openai/sft' in command('sft','http://sft/v1','terminal-bench@2.0','out',3,30,'medium')
    with tempfile.TemporaryDirectory() as tmp:
        result=Path(tmp)/'result.json'
        result.write_text(json.dumps({'task_name':'test','verifier_result':{'rewards':{'reward':1}}}))
        assert parse_results(tmp)[0]['passed']
        result.write_text(json.dumps({'task_name':'test','verifier_result':None}))
        try:
            parse_results(tmp)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Evaluation accepted missing rewards')
    passed('distinct inference routing and fail-closed Harbor result parsing')
    if args.remote_sample:
        if not __import__('os').environ.get('HF_JOB_ID'):
            raise RuntimeError('--remote-sample is restricted to HF Jobs')
        subprocess.run([sys.executable,str(root/'prep_data.py'),'--train','4','--val','2','--scan_limit','2000'],check=True)
        subprocess.run([sys.executable,str(root/'leak_check.py'),'--train','data/train.jsonl',
            '--val','data/val.jsonl','--eval_tasks','data/eval_tasks.json'],check=True)
        subprocess.run([sys.executable,str(root/'train_lora.py'),'--render-only'],check=True)
        passed('bounded real dataset preparation, benchmark gate and CPU render on HF')
    report['status']='passed'
    report['not_validated']=['30B weight loading','CUDA/bitsandbytes quantization','GPU memory and full training','live Harbor/Docker inference']
    Path('logs').mkdir(exist_ok=True)
    Path('logs/cpu_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
