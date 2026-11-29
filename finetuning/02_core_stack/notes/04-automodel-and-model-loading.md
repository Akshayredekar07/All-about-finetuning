# **04 – AutoModel and Model Loading**

This note covers the Auto classes, what `AutoModel` returns versus a task head, configs, and every way to load a model: dtype, device placement, quantization, attention backend, and memory math.


`torch_dtype` is renamed `dtype`; loading with `dtype="auto"` reads the dtype stored in the checkpoint; `device_map` needs `accelerate`; v5 is PyTorch-only. The memory arithmetic was run in Python. Exact class lists change between releases, so lab 08 prints `AutoModelFor*` names from your installed version.

## **What you will learn**

- What the Auto classes do and how they pick a class from `config.json`
- `AutoModel` (hidden states) versus `AutoModelForX` (task head)
- Pooling hidden states into a sentence vector, with the padding mask
- Config inspection and creating a model from scratch
- Loading: `dtype`, `device_map`, 8-bit and 4-bit, attention backends
- Memory math, and how to check what you really loaded

---

## **Installation**

```bash
pip install -U transformers accelerate bitsandbytes
```

`bitsandbytes` needs an NVIDIA GPU. Without one, skip the quantization cells. Run the shared setup cell from note 01 first.

---

## **1. What the Auto classes do**

`AutoModel.from_pretrained(name)` downloads `config.json`, reads `model_type` (for example `"bert"`), and builds the matching class (`BertModel`). You never import the concrete class.

```python
from transformers import AutoConfig, AutoModel, AutoTokenizer

name = "google-bert/bert-base-uncased"
config = AutoConfig.from_pretrained(name)
print(config.model_type)           # 'bert'
print(config.architectures)        # ['BertForMaskedLM']  - what the checkpoint was saved as

model = AutoModel.from_pretrained(name)
print(type(model).__name__)        # BertModel
```

Same code, different checkpoint, different architecture. That is why the Auto classes are the default.

### **Class map**

| Class | Output | Typical use |
|---|---|---|
| `AutoModel` | hidden states only (no head) | embeddings, feature extraction, custom heads |
| `AutoModelForSequenceClassification` | logits `(batch, num_labels)` | sentiment, NLI |
| `AutoModelForTokenClassification` | logits `(batch, seq, num_labels)` | NER, POS |
| `AutoModelForQuestionAnswering` | start and end logits | extractive QA |
| `AutoModelForMaskedLM` | logits `(batch, seq, vocab)` | fill-mask, BERT-style pretraining |
| `AutoModelForCausalLM` | logits `(batch, seq, vocab)` | GPT, Llama, Qwen, chat models |
| `AutoModelForSeq2SeqLM` | encoder-decoder logits | T5, BART, NLLB |
| `AutoModelForImageClassification` | logits | ViT |
| `AutoModelForSpeechSeq2Seq` | encoder-decoder logits | Whisper |
| `AutoModelForCTC` | frame logits | wav2vec2 |
| `AutoModelForImageTextToText` | generated text | vision-language chat models |

Companion classes: `AutoTokenizer` (text), `AutoImageProcessor` (images), `AutoFeatureExtractor` (audio), `AutoProcessor` (anything multimodal: wraps the others).

If a checkpoint was not trained for that head, the head is **randomly initialised** and Transformers prints a warning such as "Some weights of ... were not initialized from the model checkpoint". For fine-tuning that is expected. For using the model as is, it means the output is meaningless until you train.

---

## **2. `AutoModel` outputs**

```python
tok   = AutoTokenizer.from_pretrained(name)
model = AutoModel.from_pretrained(name).eval()

enc = tok(["I love this.", "Terrible."], padding=True, return_tensors="pt")

import torch
with torch.no_grad():
    out = model(**enc)

out.last_hidden_state.shape     # (batch, seq, hidden) = (2, seq, 768)
out.pooler_output.shape         # (batch, 768)   BERT only: [CLS] through a dense layer and tanh
```

`last_hidden_state` has one vector per token. To get one vector per sentence you must pool.

### **Pooling with the attention mask**

| Method | Formula | Note |
|---|---|---|
| CLS | `h[:, 0]` | what BERT classification heads use |
| Mean | masked average over real tokens | the usual choice for sentence embeddings |
| Max | masked maximum | rarer |
| Last token | `h[:, last real index]` | for decoder models, which only see the past |

Mean pooling, complete code. Padding must not be averaged in:

```python
def mean_pool(last_hidden_state, attention_mask):
    """Average the vectors of real tokens only. Returns (batch, hidden)."""
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)     # (b, seq, 1)
    summed = (last_hidden_state * mask).sum(dim=1)                     # (b, hidden)
    counts = mask.sum(dim=1).clamp(min=1e-9)                           # (b, 1) number of real tokens
    return summed / counts
```

Tiny worked case: one sentence, hidden size 2, three real tokens with vectors `[1,0]`, `[3,2]`, `[2,4]`, and one padding token `[9,9]` (mask 1,1,1,0). Sum of real = `[6,6]`, count = 3, mean = `[2,2]`. Including the padding row would give `[15,15]/4 = [3.75,3.75]`, which is wrong.

For a decoder with **left** padding, the last token is at index `-1` for every row. With right padding, use `attention_mask.sum(1) - 1`.

### **Why classification heads work**

```python
from transformers import AutoModelForSequenceClassification

clf = AutoModelForSequenceClassification.from_pretrained(
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
).eval()

with torch.no_grad():
    logits = clf(**enc).logits                # (2, 2)

probs = torch.softmax(logits, dim=-1)
pred  = probs.argmax(dim=-1)
print([clf.config.id2label[int(i)] for i in pred])
```

A head is a small layer on top of the encoder. For a new task, load with the label count:

```python
clf = AutoModelForSequenceClassification.from_pretrained(
    name, num_labels=3,
    id2label={0: "neg", 1: "neu", 2: "pos"},
    label2id={"neg": 0, "neu": 1, "pos": 2},
)
```

When you pass labels, the model also computes the loss itself: `out = clf(**enc, labels=labels)`, then `out.loss`.

---

## **3. Config**

```python
config = AutoConfig.from_pretrained(name)

config.hidden_size            # 768
config.num_hidden_layers      # 12
config.num_attention_heads    # 12
config.intermediate_size      # 3072
config.vocab_size             # 30522
config.max_position_embeddings  # 512

config.to_dict()
config.save_pretrained("../outputs/my-config")
```

Change a value at load time:

```python
config = AutoConfig.from_pretrained(name, num_labels=5, hidden_dropout_prob=0.2)
model  = AutoModelForSequenceClassification.from_pretrained(name, config=config)
```

### **A model from scratch (random weights)**

```python
from transformers import AutoModel, AutoConfig

cfg = AutoConfig.from_pretrained(name)
cfg.num_hidden_layers = 4            # a small BERT
model = AutoModel.from_config(cfg)   # random weights, nothing downloaded except config
```

`from_pretrained` loads weights. `from_config` does not. Mixing them up is a common reason a "fine-tuned" model performs like a random one.

### **Counting parameters**

```python
total      = sum(p.numel() for p in model.parameters())
trainable  = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"{total:,} total, {trainable:,} trainable")
```

BERT base has about 109.5 million parameters, of which the token embedding alone is 23,440,896 (note 02).

---

## **4. Loading options**

### **dtype (renamed from `torch_dtype`)**

```python
import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(name, dtype="auto")     # dtype stored in the checkpoint
```

| Value | Result |
|---|---|
| not given | float32 weights (4 bytes per parameter) in the default case |
| `"auto"` | the dtype in `config.json`, often bfloat16 |
| `torch.float16` | needed on GPUs without bf16 (T4) |
| `torch.bfloat16` | same range as float32, preferred on Ampere and newer |

`torch_dtype=` was the old name; v5 uses `dtype=`. Search your code for `torch_dtype`.

Check what you really got:

```python
print(next(model.parameters()).dtype)
```

### **Device placement**

```python
model.to("cuda")                                               # whole model on one GPU

model = AutoModelForCausalLM.from_pretrained(name, device_map="auto")   # needs accelerate
print(model.hf_device_map)                                     # which layer is where
```

| Option | Behaviour |
|---|---|
| `device_map="auto"` | fills GPUs, then CPU, then disk |
| `device_map={"": 0}` | everything on GPU 0 |
| `device_map="cpu"` | CPU only |
| `max_memory={0: "10GiB", "cpu": "30GiB"}` | caps per device |

Do not call `.to("cuda")` on a model loaded with `device_map`; it is already placed. Do not pass both `device` and `device_map` to a pipeline (note 01).

### **Quantization (NVIDIA GPU)**

```python
from transformers import BitsAndBytesConfig

bnb4 = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16 if BF16 else torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb4, device_map="auto")

bnb8 = BitsAndBytesConfig(load_in_8bit=True)
```

| Mode | Bytes per weight | Used for |
|---|---|---|
| float32 | 4 | training small models, reference |
| bf16 / fp16 | 2 | normal inference and training |
| int8 | 1 | inference with a small quality cost |
| nf4 (4-bit) | about 0.5 | QLoRA: a frozen quantized base plus trained adapters (Stage 03) |

Quantized models are mostly for inference or as the frozen base in QLoRA. Do not train their weights directly.

### **Attention backend**

```python
model = AutoModelForCausalLM.from_pretrained(name, dtype="auto", attn_implementation="sdpa")
```

| Value | Meaning |
|---|---|
| `"sdpa"` | PyTorch scaled-dot-product attention, a safe default |
| `"eager"` | plain implementation; needed when you want `output_attentions=True` |
| `"flash_attention_2"` | fastest on supported GPUs; needs the `flash-attn` package and fp16 or bf16 |

If a backend is unsupported, loading raises an error. Fall back to `"sdpa"`.

### **Other useful arguments**

| Argument | Meaning |
|---|---|
| `revision="..."` | branch, tag, or commit |
| `trust_remote_code=True` | runs code from the repo. Only for repos you have read |
| `local_files_only=True` | never hit the network |
| `low_cpu_mem_usage=True` | avoids a full extra copy while loading; the default when `device_map` is used |
| `output_hidden_states=True` | return every layer's hidden states |
| `ignore_mismatched_sizes=True` | skip weights whose shapes differ (a new head size) |

---

## **5. Memory math**

Weights only:

$$\text{bytes}\approx N_{params}\times \text{bytes per parameter}$$

| Model | fp32 | bf16 / fp16 | int8 | 4-bit |
|---|---|---|---|---|
| 109.5M (BERT base) | 0.44 GB | 0.22 GB | 0.11 GB | 0.05 GB |
| 1.7B | 6.8 GB | 3.4 GB | 1.7 GB | 0.85 GB |
| 4B | 16 GB | 8 GB | 4 GB | 2 GB |
| 7B | 28 GB | 14 GB | 7 GB | 3.5 GB |

These count weights only. Real use needs more: activations, the KV cache for generation (note 09), and during training the gradients and optimizer states. Full fine-tuning with AdamW in mixed precision needs roughly 16 bytes per parameter in total (about 4 for fp32 master weights, 4 + 4 for Adam moments, 2 for weights, 2 for gradients), so a 1.7B model wants about 27 GB. That is why Stage 03 uses LoRA.

A quick check on a loaded model:

```python
print(f"{model.get_memory_footprint() / 1e9:.2f} GB")
```

---

## **6. Saving, reloading, sharing**

```python
model.save_pretrained("../outputs/my-model")           # safetensors format by default
tok.save_pretrained("../outputs/my-model")             # keep the pair together

model = AutoModel.from_pretrained("../outputs/my-model")
model.push_to_hub("username/my-model")                 # write token needed
```

`safetensors` files are safe to load (no pickled code). They are large, so they are git-ignored. Save the model and tokenizer in the same folder.

---

## **7. Other modalities**

```python
from transformers import AutoImageProcessor, AutoModelForImageClassification
proc  = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
vit   = AutoModelForImageClassification.from_pretrained("google/vit-base-patch16-224").eval()
pixel = proc(images=image, return_tensors="pt")          # pixel_values (1, 3, 224, 224)
logits = vit(**pixel).logits

from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
fe   = AutoFeatureExtractor.from_pretrained("superb/wav2vec2-base-superb-ks")
```

Labs 09 and 10 cover these. The pattern never changes: preprocessor, model, logits, argmax, `id2label`.

---

## **Pitfalls**

| Symptom | Cause | Fix |
|---|---|---|
| `TypeError` or warning about `torch_dtype` | renamed in v5 | use `dtype=` |
| "Some weights were not initialized" on a task head | new head, expected | train it, or ignore if only extracting features |
| CUDA out of memory on load | float32 default, or the model is too big | `dtype="auto"` or bf16, then `device_map="auto"` or 4-bit |
| `.to("cuda")` fails after `device_map` | model already dispatched | remove `.to` |
| mean embeddings differ with batch size | padding averaged in | use `mean_pool` with the mask |
| size-mismatch error loading a new head | `num_labels` differs from the checkpoint | `ignore_mismatched_sizes=True` |
| fp16 NaN or overflow | fp16 range on a model trained in bf16 | bf16 if supported, otherwise float32 |
| `flash_attention_2` import error | package or GPU missing | use `"sdpa"` |
| unexpected slowness | model still on CPU | check `next(model.parameters()).device` |

---

## **Lab map**

| Lab | Covers | Old notebook |
|---|---|---|
| `08_automodel_text` | `AutoConfig`, `AutoModel`, mean pooling, sequence classification, token classification, QA, fill-mask, dtype and device loading, 4-bit load, memory footprint | `10-transformer-automodel` |
| `09_automodel_vision` | image processor, ViT classification | `11-automodel-for-vision` |
| `10_automodel_audio` | feature extractor, audio classification, Whisper | `12-audomodel-for-audio` |

Result to save: a table of the same model in fp32, bf16, int8, 4-bit with measured memory, saved as `02_core_stack/results/model_memory.md`.