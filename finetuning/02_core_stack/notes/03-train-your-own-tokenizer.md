# **03 – Train Your Own Tokenizer**

## **What you will learn**

- Why and when to train a tokenizer instead of reusing one
- BPE by hand, with the exact merge order on a small corpus
- Training BPE with `tokenizers` and checking the result
- Why the post-processor matters (special tokens in the right places)
- Wrapping the tokenizer for `transformers`, saving to `outputs/`, and reloading
- Vocabulary size trade-offs, and the embedding cost

---

## **Installation**

```bash
pip install -U transformers tokenizers datasets
```

Run the shared setup cell from note 01 first. All saved tokenizers go to `../outputs/`, which is git-ignored.

---

## **1. When to train your own**

| Situation | Reuse the pretrained tokenizer? |
|---|---|
| Fine-tuning a pretrained model | **Yes, always.** The model's embeddings are tied to its ids |
| New domain, same language (legal, medical) | Usually yes; check token counts first |
| New language or script missing from the vocabulary | Consider training one, but then you are pretraining a model too |
| Training a model from scratch | Train one on your own corpus |

Changing the tokenizer of an already trained model breaks it: id 1234 would point to a different embedding row. Training a tokenizer is for from-scratch models and for learning how the mechanism works.

---

## **2. BPE by hand**

**Byte Pair Encoding** starts from characters and repeatedly merges the most frequent adjacent pair into a new token.

Corpus as word counts (each word ends with `</w>` so that word ends are visible):

| Word | Count |
|---|---|
| `l o w </w>` | 5 |
| `l o w e r </w>` | 2 |
| `n e w e s t </w>` | 6 |
| `w i d e s t </w>` | 3 |

Count adjacent pairs, weighted by word frequency. `(e, s)` occurs in `newest` (6) and `widest` (3): **9**. `(s, t)` is also 9, `(e, w)` is 6, `(l, o)` is 7, `(o, w)` is 7.

Complete code:

```python
from collections import Counter


def get_stats(vocab):
    """Count adjacent symbol pairs, weighted by word frequency."""
    pairs = Counter()
    for word, freq in vocab.items():
        symbols = word.split()
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge_vocab(pair, vocab):
    """Merge every occurrence of `pair` into one symbol.

    Walks each word left to right, so it merges only real adjacent matches and never
    rewrites a longer symbol that merely contains the characters.
    """
    a, b = pair
    merged = {}
    for word, freq in vocab.items():
        symbols, i, out = word.split(), 0, []
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        merged[" ".join(out)] = freq
    return merged


corpus = {"l o w </w>": 5, "l o w e r </w>": 2, "n e w e s t </w>": 6, "w i d e s t </w>": 3}
merges = []
for step in range(1, 11):
    stats = get_stats(corpus)
    best = max(stats, key=stats.get)          # ties: the pair seen first wins
    merges.append(best)
    print(step, best, stats[best])
    corpus = merge_vocab(best, corpus)
print(corpus)
```

Run output, verified:

| Step | Pair merged | Count | New token |
|---|---|---|---|
| 1 | (e, s) | 9 | `es` |
| 2 | (es, t) | 9 | `est` |
| 3 | (est, `</w>`) | 9 | `est</w>` |
| 4 | (l, o) | 7 | `lo` |
| 5 | (lo, w) | 7 | `low` |
| 6 | (n, e) | 6 | `ne` |
| 7 | (ne, w) | 6 | `new` |
| 8 | (new, est`</w>`) | 6 | `newest</w>` |
| 9 | (low, `</w>`) | 5 | `low</w>` |
| 10 | (w, i) | 3 | `wi` |

After step 10 the corpus is `low</w>` ×5, `low e r </w>` ×2, `newest</w>` ×6, `wi d est</w>` ×3.

Two ties happen (step 1 `(e,s)` vs `(s,t)`, both 9; step 4 `(l,o)` vs `(o,w)`, both 7), and `max` takes the first one seen in dict order. A different tie rule gives a different but equally valid merge list. Real libraries make the rule deterministic.

**Why a symbol-by-symbol loop.** A plain string replace on the joined word can match across symbol boundaries (for example the text `e s` inside `...e st...`). The old note's `merge_vocab` had a bug of this kind. Comparing whole symbols, as above, avoids it.

### **Applying the merges to new text**

Encoding replays the learned merges in the order they were learned:

```python
def bpe_encode(word, merges):
    symbols = list(word) + ["</w>"]
    for a, b in merges:
        i, out = 0, []
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                out.append(a + b); i += 2
            else:
                out.append(symbols[i]); i += 1
        symbols = out
    return symbols

bpe_encode("lowest", merges)       # ['low', 'est</w>']
```

`lowest` never appeared in training, yet it is built from known pieces. That is the point of BPE.

### **Byte-level BPE**

GPT-2 style BPE starts from the 256 byte values instead of Unicode characters, so there is **no unknown token**: any text, in any script, is some sequence of bytes. The base vocabulary is 256, and each merge adds one token. Vocabulary size is therefore `256 + number of merges + special tokens`.

---

## **3. Training with `tokenizers`**

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

tokenizer = Tokenizer(models.BPE(unk_token=None))            # byte-level: no unknown needed
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder       = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=8000,
    min_frequency=2,
    special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),    # all 256 byte symbols
    show_progress=False,
)
```

Train from an iterator, in batches:

```python
from datasets import load_dataset

ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")

def batches(ds, size=1000):
    for i in range(0, len(ds), size):
        yield ds[i : i + size]["text"]

tokenizer.train_from_iterator(batches(ds), trainer=trainer)
print(tokenizer.get_vocab_size())
```

Or from text files: `tokenizer.train(["../outputs/corpus.txt"], trainer)`.

### **Look at what it learned**

```python
enc = tokenizer.encode("Hello, tokenization is fun!")
print(enc.tokens)
print(enc.ids)
print(tokenizer.decode(enc.ids))        # round trip: should equal the input
```

A byte-level tokenizer must decode back to the exact input. If it does not, the decoder is missing.

### **Other algorithms use the same shape**

| Algorithm | Model | Trainer | Pre-tokenizer |
|---|---|---|---|
| BPE | `models.BPE` | `BpeTrainer` | `ByteLevel` or `Whitespace` |
| WordPiece | `models.WordPiece(unk_token="[UNK]")` | `WordPieceTrainer` | `BertPreTokenizer` |
| Unigram | `models.Unigram()` | `UnigramTrainer` | `Metaspace` |

---

## **4. Post-processor: special tokens in the right place**

The tokenizer above adds no special tokens. A model that expects `<s> text </s>` would get bare text. The **post-processor** adds them.

```python
bos = tokenizer.token_to_id("<s>")
eos = tokenizer.token_to_id("</s>")

tokenizer.post_processor = processors.TemplateProcessing(
    single="<s> $A </s>",
    pair="<s> $A </s> $B:1 </s>:1",
    special_tokens=[("<s>", bos), ("</s>", eos)],
)

print(tokenizer.encode("Hello world").tokens)        # ['<s>', ..., '</s>']
```

`$A` is the first sentence, `$B` the second, and `:1` gives that part type id 1 (the `token_type_ids` from note 02). The old note skipped this step, so its saved tokenizer produced ids without start and end tokens.

---

## **5. Wrap for `transformers`**

The raw `Tokenizer` has no `padding`, `return_tensors`, or chat features. The wrapper adds them.

```python
from transformers import PreTrainedTokenizerFast

hf_tok = PreTrainedTokenizerFast(
    tokenizer_object=tokenizer,
    bos_token="<s>",
    eos_token="</s>",
    unk_token="<unk>",
    pad_token="<pad>",
)

batch = hf_tok(["Hello world", "Training a tokenizer"], padding=True, return_tensors="pt")
print(batch["input_ids"].shape, batch["attention_mask"])
```

Declare every special token on the wrapper. Without `pad_token`, `padding=True` raises the same "no padding token" error as GPT-2.

### **Save and reload**

```python
hf_tok.save_pretrained("../outputs/my-tokenizer")

from transformers import AutoTokenizer
reloaded = AutoTokenizer.from_pretrained("../outputs/my-tokenizer")

text = "Hello, tokenization is fun!"
assert reloaded(text)["input_ids"] == hf_tok(text)["input_ids"]
```

The assert is the lab's acceptance check: a reloaded tokenizer must give identical ids. To use it on the Hub, `hf_tok.push_to_hub("username/my-tokenizer")` with the write token.

### **Raw file only**

```python
tokenizer.save("../outputs/my-tokenizer/tokenizer.json")
tokenizer = Tokenizer.from_file("../outputs/my-tokenizer/tokenizer.json")
```

---

## **6. Training from an existing tokenizer's recipe**

To keep a model's design but fit a new corpus (same algorithm, special tokens, and normalization, new vocabulary):

```python
old = AutoTokenizer.from_pretrained("openai-community/gpt2")
new = old.train_new_from_iterator(batches(ds), vocab_size=8000)
new.save_pretrained("../outputs/gpt2-style-8k")
```

Use this when you want a domain tokenizer that behaves like a known one. It is a new vocabulary, so it still cannot be used with the old model's weights.

---

## **7. Choosing the vocabulary size**

The embedding table is `V × d_model` and, for models with a separate output head, so is the output layer.

| V | d_model | Embedding parameters |
|---|---|---|
| 8,000 | 512 | 4,096,000 |
| 32,000 | 768 | 24,576,000 |
| 50,257 | 768 | 38,597,376 |
| 128,000 | 4,096 | 524,288,000 |

| Larger vocabulary | Smaller vocabulary |
|---|---|
| shorter sequences, so cheaper attention and more text per context window | longer sequences |
| more rare tokens with little training signal | every token is seen often |
| bigger embedding and output layers | smaller model |

A rule of thumb for small experiments is 8k to 32k. Measure tokens per word on your own text: lower is better, as long as rare tokens still occur enough times.

### **Compare tokenizers on your data**

```python
def tokens_per_word(tok, texts):
    n_tok  = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    n_word = sum(len(t.split()) for t in texts)
    return n_tok / n_word
```

Run it for English, Hindi, and code across three tokenizers. Lab 07 stores the numbers in `../results/tokenizer_token_counts.md`.

---

## **Pitfalls**

| Symptom | Cause | Fix |
|---|---|---|
| decode does not match the input | no decoder set | `decoder = decoders.ByteLevel()` (or the matching one) |
| no `<s>` or `</s>` in the ids | no post-processor | `TemplateProcessing` |
| `padding=True` fails after wrapping | `pad_token` not declared on the wrapper | pass `pad_token=...` |
| reloaded tokenizer gives different ids | special tokens or normalizer not saved | save with `save_pretrained`, compare ids |
| `<unk>` appears everywhere | alphabet too small or non-byte-level model | use `ByteLevel` and `initial_alphabet` |
| fine-tuned model broken after swapping tokenizer | ids no longer match the embeddings | keep the original tokenizer |
| training is slow or runs out of memory | whole corpus loaded as one list | train from an iterator in batches |

---

## **Lab map**

| Lab | Covers |
|---|---|
| `07_train_your_own_tokenizer` | BPE by hand (checks the table above), training on WikiText-2, post-processor, wrapping, save and reload with the id-equality assert, tokens-per-word table |