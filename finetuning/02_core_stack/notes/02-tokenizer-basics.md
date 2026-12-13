# **02 – Tokenizer Basics**

This note covers the tokenizer half of the stack: how text becomes token ids, what the extra columns (`attention_mask`, `token_type_ids`) mean, and how to get character offsets back out. Everything here is what the `pipeline()` calls in note 01 do internally.

It is written for **Transformers v5** (fast tokenizers by default, Python 3.11 or newer). Lab `05_tokenizer_basics` walks this note cell by cell; lab `06_tokenizer_with_pytorch` feeds the output into a model.


## **What you will learn**

- Loading a tokenizer with `AutoTokenizer` and choosing fast vs slow
- The vocabulary, special tokens, and what a token id costs in the embedding matrix
- `encode` / `decode` and calling the tokenizer directly
- Batches: padding, truncation, `attention_mask`, and `token_type_ids` for sentence pairs
- Character offsets with `return_offsets_mapping`
- Adding new tokens and resizing the embedding matrix
- Padding side: right vs left, and why generation wants left
- Saving and reloading a tokenizer

---

## **Installation**

```bash
pip install -U transformers tokenizers datasets
```

Run the shared setup cell from note 01 first. Saved tokenizers go to `../outputs/`, which is git-ignored.

---

## **1. Loading a tokenizer**

```python
from transformers import AutoTokenizer

# ── from the Hub, matched to the model you will load in note 04 ─────────────
tok = AutoTokenizer.from_pretrained("bert-base-uncased")

# ── from a local folder (a tokenizer you saved or trained in note 03) ───────
tok = AutoTokenizer.from_pretrained("../outputs/my-tokenizer")

# ── slow (pure Python) implementation, for comparison or debugging ──────────
tok_slow = AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=False)
```

The tokenizer must come from the same repo as the model. The model's embedding rows are indexed by the tokenizer's ids, so a mismatched pair silently produces garbage.

Fast tokenizers (Rust backed, `use_fast=True` by default in v5) are much faster on large datasets and are the only ones that support `return_offsets_mapping`.

---

## **2. Vocabulary and special tokens**

```python
print("vocab size:", tok.vocab_size)                    # 30522 for bert-base-uncased
print("special tokens:", tok.special_tokens_map)
# {'cls_token': '[CLS]', 'sep_token': '[SEP]', 'pad_token': '[PAD]',
#  'unk_token': '[UNK]', 'mask_token': '[MASK]'}

print("id of [CLS]:", tok.cls_token_id)                 # 101
print("token of id 101:", tok.convert_ids_to_tokens(101))  # [CLS]
print("token of id 7592:", tok.convert_ids_to_tokens(7592))  # '##ing' style pieces exist too
```

**What an id costs.** The embedding matrix has one row per vocab entry, so BERT base spends 30522 × 768 = 23,440,896 parameters on token embeddings alone (this is the number note 04 quotes). A bigger vocabulary costs `vocab_size × hidden_size` parameters, which is why note 03 treats vocab size as a real decision.

WordPiece note: BERT splits unknown or long words into pieces with a `##` prefix, so "tokenization" may become `token`, `##ization`. One word is not always one token.

---

## **3. Encoding and decoding**

```python
ids = tok.encode("Hello world")            # [101, 7592, 2088, 102]
print("ids:", ids)
print("tokens:", tok.convert_ids_to_tokens(ids))   # ['[CLS]', 'hello', 'world', '[SEP]']
print("decoded:", tok.decode(ids))                 # 'hello world' (special tokens skipped)

enc = tok("Hello world", add_special_tokens=False)
print("no specials:", enc["input_ids"])            # [7592, 2088]
```

Calling the tokenizer (`tok(text)`) is the same as `encode` but returns a dict with `input_ids` and, by default, an `attention_mask`. `add_special_tokens=False` drops [CLS] and [SEP]. `decode(ids, skip_special_tokens=False)` keeps them.

---

## **4. Batches: padding, truncation, masks**

```python
texts = ["short", "a much longer sentence than the first one"]

# ── pad to the longest in the batch, truncate to the model limit ────────────
enc = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")

print("shape:", enc["input_ids"].shape)        # (2, longest)
print("input_ids:", enc["input_ids"])
print("attention_mask:", enc["attention_mask"])
print("token_type_ids:", enc["token_type_ids"])
```

- `padding=True` pads shorter sequences with [PAD] (id 0) up to the longest in the batch. `padding="max_length"` pads to `max_length` instead.
- The `attention_mask` is 1 for real tokens and 0 for padding, so the model ignores the pads.
- `truncation=True` with `max_length` cuts anything past the model limit. BERT's limit is 512 tokens, including [CLS] and [SEP].
- `token_type_ids` (also called segment ids) are 0 for the first sentence and 1 for the second in a pair:

```python
pair = tok("A short question.", "A longer context sentence.", return_tensors="pt")
print("token_type_ids:", pair["token_type_ids"][0])
# tensor([0, 0, ..., 0, 1, 1, ..., 1, 0])  ([SEP] of the first part stays 0)
```

`return_tensors="pt"` returns torch tensors, ready for `model(**enc)` in note 04.

---

## **5. Character offsets**

Fast tokenizers can map every token back to its character span in the original string:

```python
text = "My name is Sarah and I live in London."
enc = tok(text, return_offsets_mapping=True)

for token, (start, end) in zip(enc.tokens(), enc["offset_mapping"]):
    print(f"{token:>10}  {start:>2}:{end:<2}  {text[start:end]!r}")
```

Special tokens get offset `(0, 0)`. This is why NER `start` and `end` stay correct when a word is split into pieces (note 01): the offsets come from the tokenizer, not from re-splitting the string.

---

## **6. Adding new tokens**

```python
# ── add domain tokens, then grow the embedding matrix to match ─────────────
num_added = tok.add_tokens(["[ENTITY]", "[DATE]"])
print("added:", num_added)

import torch
from transformers import AutoModel

model = AutoModel.from_pretrained("bert-base-uncased")
model.resize_token_embeddings(tok.vocab_size + num_added)
```

`add_tokens` appends to the vocabulary; `add_special_tokens` does the same but marks them as special. After either, you must call `resize_token_embeddings` on the model or the new ids have no embedding rows. Saving the tokenizer (`save_pretrained`) keeps the new tokens; the resized model is saved separately (note 04).

---

## **7. Padding side**

```python
tok.padding_side = "right"     # default: pads after the real tokens
tok.padding_side = "left"      # pads before, so the last token is always real
```

With right padding, a generative model continues from the pad tokens at the end, so for text generation you want `padding_side="left"` (note 06). For classification the side does not matter as long as the `attention_mask` is passed with the batch.

---

## **8. Saving and reloading**

```python
tok.save_pretrained(OUT / "my-tokenizer")     # tokenizer_config.json, vocab, added tokens
tok2 = AutoTokenizer.from_pretrained(OUT / "my-tokenizer")
print("reloaded vocab size:", tok2.vocab_size)
```

Everything the tokenizer learned (vocab, merges, special tokens, added tokens, padding side in config) lands in the folder. Reload with `from_pretrained` exactly like a Hub repo.

---

## **Pitfalls**

| Symptom | Cause | Fix |
|---|---|---|
| model output is garbage with a "correct" tokenizer | tokenizer and model from different repos | load both from the same model id |
| `return_offsets_mapping` fails or is missing | slow (pure Python) tokenizer | use the fast tokenizer (`use_fast=True`, the default) |
| sequences longer than 512 crash the model | no truncation | pass `truncation=True, max_length=512` |
| loss ignores padding positions in the score | attention mask dropped | always pass the full `enc` dict to the model |
| new tokens produce random vectors | embedding matrix not resized | call `resize_token_embeddings` after `add_tokens` |
| generation continues into pad tokens | right padding with a decoder | set `tok.padding_side = "left"` for generation |
| one word becomes several tokens | WordPiece/BPE subwords, not a bug | check `tok.convert_ids_to_tokens(ids)` |

---

## **Lab map**

| Lab | Covers | Note |
|---|---|---|
| `05_tokenizer_basics` | loading, vocab, encode/decode, padding, truncation, masks, offsets, added tokens | this note |
| `06_tokenizer_with_pytorch` | `return_tensors="pt"`, `model(**enc)`, embedding shape, padding side | this note plus note 04 |

Each lab saves its findings (what ran, what failed, timings) to `02_core_stack/results/` and large outputs to `02_core_stack/outputs/`.
