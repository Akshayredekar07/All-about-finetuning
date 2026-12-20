"""Text-only QLoRA using the pinned multimodal checkpoint and native token masks."""
import argparse
import json
from pathlib import Path
from runtime import config, tokenizer, encode, verify_mask

TARGETS = r'model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)'


def load_rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]


def prepare_rows(rows, tok, max_length):
    if not rows:
        raise ValueError('Empty training/validation split')
    processed = []
    for row in rows:
        enc = encode(tok, row['messages'])
        verify_mask(enc, tok)
        if len(enc['input_ids']) > max_length:
            raise ValueError('Refusing to truncate: prepare data again with the configured max_length')
        processed.append({'input_ids': enc['input_ids'], 'assistant_masks': enc['assistant_masks']})
    return processed


def render_check(rows, tok, path):
    lines = []
    for row in rows[:20]:
        stats = verify_mask(row, tok)
        trained = [t for t,m in zip(row['input_ids'], row['assistant_masks']) if m]
        lines.extend([json.dumps(stats), 'FULL:\n'+tok.decode(row['input_ids']),
                      'SUPERVISED:\n'+tok.decode(trained)])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('\n'.join(lines), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config')
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--out_dir', default='outputs/muse-glimmer-1.5-terminal-sft')
    for flag, typ in [('epochs',float),('lr',float),('r',int),('alpha',int),('max_length',int),('bs',int),('grad_accum',int)]:
        ap.add_argument('--'+flag,type=typ)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--render-only',action='store_true')
    ap.add_argument('--no_qlora',action='store_true')
    args = ap.parse_args(); cfg = config(args.config); tr = cfg['training']; method = cfg['method']
    tok = tokenizer(cfg)
    max_length = args.max_length or tr['max_length']
    train = prepare_rows(load_rows(Path(args.data_dir)/'train.jsonl'),tok,max_length)
    val = prepare_rows(load_rows(Path(args.data_dir)/'val.jsonl'),tok,max_length)
    render_check(train,tok,'logs/render_check.txt')
    if args.render_only:
        print('CPU render check passed; no model weights loaded.'); return
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer
    if not torch.cuda.is_available():
        raise RuntimeError('GPU training requires CUDA; use --render-only for CPU validation')
    set_seed(tr['seed']); torch.cuda.reset_peak_memory_stats()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = None if args.no_qlora else BitsAndBytesConfig(load_in_4bit=True,
        bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=[
            'model.vision_tower','model.vision_adapter','model.vision_projection','lm_head'])
    model = AutoModelForImageTextToText.from_pretrained(cfg['model']['name'],
        revision=cfg['model']['revision'], dtype=dtype, quantization_config=quant,
        device_map={'':0}, attn_implementation='sdpa')
    model.config.use_cache = False
    lora = LoraConfig(r=args.r or method['lora_r'],lora_alpha=args.alpha or method['lora_alpha'],
        lora_dropout=method['lora_dropout'],bias='none',target_modules=TARGETS,task_type='CAUSAL_LM')
    options = SFTConfig(output_dir=args.out_dir,num_train_epochs=args.epochs or tr['epochs'],
        max_steps=20 if args.smoke else -1,per_device_train_batch_size=args.bs or tr['per_device_batch_size'],
        per_device_eval_batch_size=1,gradient_accumulation_steps=args.grad_accum or tr['gradient_accumulation_steps'],
        learning_rate=args.lr or tr['learning_rate'],lr_scheduler_type='cosine',warmup_steps=0.05,
        weight_decay=0.,logging_steps=1 if args.smoke else 10,eval_strategy='steps',
        eval_steps=10 if args.smoke else 50,save_strategy='steps',save_steps=10 if args.smoke else 50,
        save_total_limit=2,bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,
        max_length=max_length,assistant_only_loss=True,packing=False,
        gradient_checkpointing=True,seed=tr['seed'],report_to='none')
    trainer = SFTTrainer(model=model,args=options,processing_class=tok,peft_config=lora,
        train_dataset=Dataset.from_list(train[:64] if args.smoke else train),
        eval_dataset=Dataset.from_list(val[:32] if args.smoke else val))
    batch = trainer.data_collator([trainer.train_dataset[0]])
    expected = train[0]['assistant_masks']
    labels = batch['labels'][0].tolist()[:len(expected)]
    if any((label != -100) != bool(mask) for label,mask in zip(labels,expected)):
        raise RuntimeError('Collator labels disagree with the assistant mask')
    trainer.model.print_trainable_parameters(); trainer.train()
    metrics = trainer.evaluate()
    dest = Path(args.out_dir); trainer.save_model(str(dest/'adapter')); tok.save_pretrained(dest/'adapter')
    import transformers, trl, peft
    summary = {'args':vars(args),'config':cfg,'final_eval':metrics,
        'versions':{'torch':torch.__version__,'transformers':transformers.__version__,
                    'trl':trl.__version__,'peft':peft.__version__},
        'peak_vram_gb':torch.cuda.max_memory_allocated()/1e9,'log_history':trainer.state.log_history}
    (dest/'run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
