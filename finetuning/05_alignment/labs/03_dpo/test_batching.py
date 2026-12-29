"""Offline CPU tests for variable-length batching and OOM row preservation."""

import argparse
import contextlib
import io
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from evaluate import generate_batch, generated_batches
from hf_worker import evaluation_commands
from launch import build_command


class BatchedEvaluationTests(unittest.TestCase):
    def test_left_padded_batch_matches_individual_greedy_generations(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        words = ['[PAD]', '[UNK]', '[EOS]', 'user', 'book', 'a', 'cab']
        backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token='[UNK]'))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='[PAD]',
                                           unk_token='[UNK]', eos_token='[EOS]', padding_side='left')
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(words), n_positions=32,
                               n_embd=16, n_layer=1, n_head=2,
                               eos_token_id=2, pad_token_id=0, bos_token_id=3)).eval()
        prompts = ['user', 'user book a cab', 'book cab']
        def stop(ids):
            return ids[:ids.index(2) + 1] if 2 in ids else ids
        single = [stop(generate_batch(model, tokenizer, [prompt], 4)[0]) for prompt in prompts]
        batched = [stop(ids) for ids in generate_batch(model, tokenizer, prompts, 4)]
        self.assertEqual(single, batched)
        self.assertEqual(next(model.parameters()).device.type, 'cpu')

    def test_oom_fallback_preserves_every_row_exactly_once(self):
        items = [({'id': i}, f'prompt {i}') for i in range(7)]
        def fake_generate(model, tokenizer, prompts, maximum):
            if len(prompts) > 2:
                raise torch.OutOfMemoryError('simulated')
            return [[int(prompt.split()[-1])] for prompt in prompts]
        with patch('evaluate.generate_batch', side_effect=fake_generate), \
             patch('evaluate.torch.cuda.is_available', return_value=False), \
             contextlib.redirect_stdout(io.StringIO()):
            batches = list(generated_batches(None, None, items, 8, 4))
        self.assertEqual([row['id'] for batch, _ in batches for row, _ in batch], list(range(7)))
        self.assertEqual([ids[0] for _, tokens in batches for ids in tokens], list(range(7)))

    def test_batch_setting_reaches_both_models_and_is_validated(self):
        args = argparse.Namespace(stage='eval', smoke=False, revision='a' * 40,
                                  data_revision=None, adapter_revision='b' * 40,
                                  adapter_run='saved-run', eval_batch_size=8)
        config = {'git_repo': 'https://example.com/repo', 'project_path': 'lab'}
        self.assertIn('--eval-batch-size 8', build_command(config, args)[2])
        for command in evaluation_commands('adapter', rows=500, batch_size=8)[:2]:
            self.assertEqual(command[command.index('--batch-size') + 1], '8')
        args.eval_batch_size = 0
        with self.assertRaises(ValueError):
            build_command(config, args)


if __name__ == '__main__':
    unittest.main()
