"""Offline CPU integration check; uses no Hub downloads and no CUDA."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_DATASETS_CACHE'] = str(__import__('pathlib').Path(__file__).resolve().parent / 'outputs' / 'datasets-cache')

import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    work = ROOT / 'outputs' / 'cpu-smoke'
    work.mkdir(parents=True, exist_ok=True)
    marker = work / 'passed.json'
    marker.unlink(missing_ok=True)
    vocab = {word: i for i, word in enumerate(['[PAD]', '[UNK]', '[EOS]', 'user', 'assistant', 'book', 'cab', 'yes', 'no'])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='[PAD]', unk_token='[UNK]', eos_token='[EOS]')
    model_dir = work / 'model'
    tokenizer.save_pretrained(model_dir)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=128, n_embd=32, n_layer=1, n_head=2, eos_token_id=2, bos_token_id=2, pad_token_id=0))
    model.save_pretrained(model_dir)
    pair = {'prompt': 'user book cab assistant ', 'chosen': 'yes [EOS]', 'rejected': 'no [EOS]'}
    pairs = work / 'pairs.jsonl'
    pairs.write_text('\n'.join(json.dumps(pair) for _ in range(4)) + '\n', encoding='utf-8')
    from dpo_loss import main as check_loss
    from train_dpo import main as train
    check_loss()
    previous_argv = sys.argv
    sys.argv = ['train_dpo.py', '--allow-unversioned-data', '--model', str(model_dir), '--train-file', str(pairs), '--val-file', str(pairs), '--output', str(work / 'adapter'), '--max-steps', '2', '--accumulation', '1', '--max-length', '64']
    try:
        train()
    finally:
        sys.argv = previous_argv
    loaded = PeftModel.from_pretrained(GPT2LMHeadModel.from_pretrained(model_dir), work / 'adapter' / 'final').eval()
    assert next(loaded.parameters()).device.type == 'cpu'
    changed = [p for name, p in loaded.named_parameters() if 'lora_B' in name]
    assert changed and any(torch.count_nonzero(p).item() for p in changed), 'adapter never updated'
    with torch.inference_mode():
        logits = loaded(**tokenizer('user book cab', return_tensors='pt')).logits
    assert torch.isfinite(logits).all()
    result = {'passed': True, 'device': 'cpu', 'steps': 2, 'adapter_reload': True, 'scope': 'synthetic wiring only; not Qwen quality or GPU memory validation'}
    marker.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
