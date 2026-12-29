"""Offline CPU regression checks for chat end-of-turn stopping."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'

import unittest
from types import SimpleNamespace

from common import align_generation_tokens
import torch
from transformers import GPT2Config, GPT2LMHeadModel


class GenerationStoppingTests(unittest.TestCase):
    def test_real_generation_stops_at_tokenizer_eos(self):
        torch.set_num_threads(2)
        model = GPT2LMHeadModel(GPT2Config(
            vocab_size=4, n_positions=16, n_embd=8, n_layer=1, n_head=2,
            eos_token_id=2, pad_token_id=1, bos_token_id=3,
        )).eval()
        # All logits tie, so greedy decoding emits token 0, the chat EOS.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        inputs = dict(input_ids=torch.tensor([[3]]), attention_mask=torch.ones((1, 1), dtype=torch.long))
        before = model.generate(**inputs, do_sample=False, max_new_tokens=4)
        self.assertEqual(before.shape[1], 5)  # Wrong EOS continues to the cap.
        align_generation_tokens(model, SimpleNamespace(eos_token_id=0, pad_token_id=1))
        after = model.generate(**inputs, do_sample=False, max_new_tokens=4)
        self.assertEqual(after.tolist(), [[3, 0]])
        self.assertEqual(model.generation_config.eos_token_id, [0, 2])
        self.assertEqual(next(model.parameters()).device.type, 'cpu')

    def test_preserves_and_deduplicates_existing_stop_ids(self):
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[2, 0, 2], pad_token_id=None))
        align_generation_tokens(model, SimpleNamespace(eos_token_id=0, pad_token_id=1))
        self.assertEqual(model.generation_config.eos_token_id, [0, 2])
        self.assertEqual(model.generation_config.pad_token_id, 1)


if __name__ == '__main__':
    unittest.main()
