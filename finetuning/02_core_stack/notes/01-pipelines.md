# **01: Pipelines**

This note covers the `pipeline()` API: one call that loads a model, preprocesses the input, runs the model, and turns the output into something readable.

It is written for **Transformers v5** (PyTorch only, Python 3.11 or newer). Several pipelines that older tutorials use were removed in v5. The section "Pipelines that no longer exist" lists them and shows the replacement for each.

Labs that go with this note: `01_pipelines_text`, `02_pipelines_vision`, `03_pipelines_audio`, `04_pipelines_multimodal`.


## **What you will learn**

- What a pipeline does between input and output
- How to list the tasks the installed version supports
- Choosing a model, a device, a dtype, and a batch size
- Every supported text, vision, audio, and multimodal task, with a runnable example
- How to replace `summarization`, `translation`, `text2text-generation`, `question-answering`, `visual-question-answering`, `image-to-text`, and `conversational`
- Feeding a whole dataset through a pipeline without loading it into memory

---

## **Installation**

```bash
pip install -U "transformers[torch]"          # PyTorch is the only backend in v5
pip install -U pillow librosa soundfile       # images and audio
pip install -U datasets accelerate            # datasets and device_map
pip list | grep -i -E "transformers|torch|tokenizers"
```

The old `transformers[tf-cpu]` and `transformers[flax]` extras from earlier notes no longer apply.

---

## **Setup Cell (top of every lab)**

```python
import importlib.util
from pathlib import Path

import torch

PLATFORM = Path("../../00_platform").resolve()          # labs run from 02_core_stack/labs

# Load the Stage 00 helper by file path (a plain `import common` would clash with finetuning/common)
spec     = importlib.util.spec_from_file_location("hf_utils", PLATFORM / "common" / "hf_utils.py")
hf_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf_utils)

cfg   = hf_utils.load_config(PLATFORM)
paths = hf_utils.setup(cfg)      # BEFORE importing transformers or datasets: moves caches, loads .env

OUT     = Path("../outputs");  OUT.mkdir(exist_ok=True)       # large files, git-ignored
RESULTS = Path("../results");  RESULTS.mkdir(exist_ok=True)   # small tables, committed

BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
FP16 = torch.cuda.is_available() and not BF16                 # a T4 has no bf16
print("device:", "cuda" if torch.cuda.is_available() else "cpu", "| bf16:", BF16, "| fp16:", FP16)
```

Models and datasets are cached in `00_platform/datasets/downloads/`, shared by every stage. Anything a lab produces that is large goes to `02_core_stack/outputs/` (already git-ignored). Tables and short findings go to `02_core_stack/results/`.

---

## **What a pipeline does**

```
input  →  preprocess  →  model forward pass  →  postprocess  →  readable output
          tokenizer /     logits or hidden        softmax, argmax,
          image processor states                  span decoding, boxes
```

| Step | Text classification example |
|---|---|
| Preprocess | tokenizer turns the sentence into `input_ids` and `attention_mask` |
| Forward | model returns logits, shape `(batch, num_labels)` |
| Postprocess | softmax, then the label with the highest probability, mapped through `id2label` |

Worked example. DistilBERT SST-2 returns logits `[-3.9, 4.1]` for a very positive sentence. Softmax gives:

$$p_{pos} = \frac{e^{4.1}}{e^{-3.9}+e^{4.1}} = \frac{1}{1+e^{-8}} = 0.99966,\qquad p_{neg}=0.00034$$

The pipeline prints `{'label': 'POSITIVE', 'score': 0.9997}`. Note 04 runs the same model without a pipeline and gets the same numbers.

---

## **Task inventory**

Never trust a list in a note. Ask the installed version:

```python
import transformers
from transformers.pipelines import get_supported_tasks

print(transformers.__version__)
print(sorted(get_supported_tasks()))
```

An unsupported task name raises a `KeyError` that prints the supported list. It does not say the task was removed, so check the list first.

| Modality | Task | Input | Output |
|---|---|---|---|
| Text | `text-classification` (alias `sentiment-analysis`) | text | label and score |
| Text | `token-classification` (alias `ner`) | text | label per token or entity |
| Text | `table-question-answering` | question and table | answer cells |
| Text | `text-generation` | prompt or chat messages | continued text |
| Text | `fill-mask` | text with a mask token | predicted words |
| Text | `zero-shot-classification` | text and labels | label scores |
| Text | `feature-extraction` | text | embeddings |
| to confirm | `decision` | to confirm | to confirm |
| Vision | `image-classification` | image | label and score |
| Vision | `object-detection` | image | boxes and labels |
| Vision | `image-segmentation` | image | masks and labels |
| Vision | `mask-generation` | image | masks without labels |
| Vision | `zero-shot-image-classification` | image and labels | label scores |
| Vision | `zero-shot-object-detection` | image and labels | boxes |
| Vision | `depth-estimation` | image | depth map |
| Vision | `image-feature-extraction` | image | embeddings |
| Vision | `keypoint-matching` | two images | matched keypoints |
| Vision | `video-classification` | video | label and score |
| Audio | `automatic-speech-recognition` | audio | text |
| Audio | `audio-classification` | audio | label and score |
| Audio | `zero-shot-audio-classification` | audio and labels | label scores |
| Audio | `text-to-audio`, `text-to-speech` | text | waveform |
| Multimodal | `image-text-to-text` | image and text or chat | text |
| Multimodal | `document-question-answering` | document image and question | answer |
| Multimodal | `any-to-any` | mixed inputs | mixed outputs |

This table is the roadmap checklist and was last checked against transformers 5.24.1. Lab 01 prints `get_supported_tasks()` and diffs it against this table, so any task that disappears or appears in a later release shows up.

---

## **Creating a pipeline**

```python
from transformers import pipeline

# ── default model for the task (fine for a first look, not for real work) ───
clf = pipeline("text-classification")

# ── a specific Hub model ────────────────────────────────────────────────────
clf = pipeline(
    "text-classification",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
)

# ── the task can be dropped when the Hub model already declares it ──────────
clf = pipeline(model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

# ── a local folder (a model you saved or fine-tuned) ────────────────────────
clf = pipeline("text-classification", model="../outputs/my-model")

# ── a model and tokenizer you already loaded ────────────────────────────────
from transformers import AutoModelForSequenceClassification, AutoTokenizer
tok   = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("distilbert/distilbert-base-uncased")
clf   = pipeline("text-classification", model=model, tokenizer=tok)
```

### **Device and dtype**

```python
# ── device unset: v5 puts the pipeline on the first accelerator it finds ────
# (CUDA, MPS, XPU) and falls back to CPU only when there is none.
clf = pipeline("text-classification", model=MODEL)

# ── force CPU ───────────────────────────────────────────────────────────────
clf = pipeline("text-classification", model=MODEL, device="cpu")     # or device=-1

# ── a specific GPU ──────────────────────────────────────────────────────────
clf = pipeline("text-classification", model=MODEL, device="cuda:0")

# ── let Accelerate place layers (big models); do NOT also pass device ───────
gen = pipeline("text-generation", model=CHAT_MODEL, device_map="auto")

# ── dtype defaults to "auto" in v5: the precision stored in the checkpoint ──
gen = pipeline("text-generation", model=CHAT_MODEL, dtype=torch.float16)
```

**Notes:**
- `device` and `device_map` cannot be used together.
- The argument is `dtype`, not `torch_dtype`. The old name appears in every older tutorial.
- A T4 has no native bf16. If a checkpoint is stored in bf16 and you want it on a T4, ask for `dtype=torch.float16`.

### **Batching**

```python
results = clf(["one", "two", "three"])               # a list is processed as a stream
results = clf(texts, batch_size=32)                  # batch on a GPU; measure before keeping it
```

Batching helps on a GPU with many short inputs. On CPU, or with a few long inputs, it can be slower. Lab 01 times `batch_size` 1, 8, and 32 on the same 200 sentences.

---

## **Text tasks**

### **text-classification**

```python
clf = pipeline("text-classification",
               model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

clf("I love this product!")
# [{'label': 'POSITIVE', 'score': 0.9998}]

clf(["I love this!", "This is terrible."])

clf("I love this!", top_k=None)        # every label with its score
```

How it works: the tokenizer cuts the text into tokens and maps them to ids, adding [CLS] and [SEP]. Shorter sentences in a batch are padded with [PAD], and the attention mask marks real tokens with 1 and padding with 0. The model returns logits of shape (batch, num_labels); softmax turns them into probabilities and `id2label` names the winner.

Other models seen in the old notes: `cardiffnlp/twitter-roberta-base-sentiment` (3 classes), `ProsusAI/finbert` (finance), `martin-ha/toxic-comment-model` (toxicity).

### **token-classification (NER)**

```python
ner = pipeline("token-classification", model="dslim/bert-base-NER",
               aggregation_strategy="simple")

ner("My name is Sarah and I live in London.")
# [{'entity_group': 'PER', 'word': 'Sarah',  'start': 11, 'end': 16, ...},
#  {'entity_group': 'LOC', 'word': 'London', 'start': 31, 'end': 37, ...}]
```

| `aggregation_strategy` | Result |
|---|---|
| `none` (default) | one row per token, with `B-` and `I-` prefixes |
| `simple` | merges tokens of one entity; groups by label |
| `first` | for a word split into pieces, uses the label of its first piece |
| `average` | averages the scores of the pieces |
| `max` | uses the piece with the highest score |

How it works: the model labels every token, so the logits have shape (batch, tokens, num_labels). Character offsets come from the tokenizer, which is why `start` and `end` stay correct when a word is split into pieces (the offsets in note 02 matter for the same reason). `B-` starts an entity, `I-` continues it, and `O` means none; `aggregation_strategy="simple"` merges the pieces of one entity.

### **text-generation, including chat**

```python
CHAT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"     # placeholder; the final pick goes in configs/models.yaml

gen = pipeline("text-generation", model=CHAT_MODEL, device_map="auto")

# ── plain prompt ────────────────────────────────────────────────────────────
gen("Once upon a time", max_new_tokens=50, do_sample=True, temperature=0.8)

# ── chat messages: the pipeline applies the model's chat template ───────────
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "Explain attention in two sentences."},
]
out = gen(messages, max_new_tokens=120)
print(out[0]["generated_text"][-1]["content"])     # the assistant's reply is the last message

gen("Prompt", max_new_tokens=50, return_full_text=False)   # drop the prompt from the output
```

A 4B model in fp16 needs about 8 GB for weights, which fits a 16 GB T4. A 1.7B model needs about 3.4 GB. Lab 01 prints `torch.cuda.max_memory_allocated()` after the first call. Sampling controls (`temperature`, `top_k`, `top_p`) are covered in note 06.

### **fill-mask**

```python
fill = pipeline("fill-mask", model="google-bert/bert-base-uncased")
fill("The capital of France is [MASK].", top_k=5)

fill("I feel [MASK] today.", targets=["happy", "sad", "tired"])    # restrict the answers
```

| Model family | Mask token |
|---|---|
| BERT, ALBERT, DeBERTa, DistilBERT | `[MASK]` |
| RoBERTa, XLM-RoBERTa | `<mask>` |

Always read the mask token from the tokenizer: `pipe.tokenizer.mask_token`.

How it works: the logits have shape (batch, tokens, vocab_size) and only the row at the mask position is used. Softmax over that row gives one probability per word in the vocabulary. Each word in `targets` must be a single token in the vocabulary, or it is skipped.

### **zero-shot-classification**

```python
zs = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

zs("I want to book a flight to Paris.",
   candidate_labels=["travel", "cooking", "sports", "technology"])

zs("I love Italian food and football.",
   candidate_labels=["food", "sports", "travel"], multi_label=True)

zs("This movie was boring.", candidate_labels=["positive", "negative"],
   hypothesis_template="The sentiment of this review is {}.")
```

How it works: the model is an NLI model. Each label becomes a hypothesis and the premise is repeated once per label, so the logits have shape (pairs, 3) for contradiction, neutral, and entailment. With a single predicted label, softmax runs over the entailment scores across labels; with `multi_label=True`, softmax compares entailment against contradiction inside each pair. Cost grows with the number of labels.

### **feature-extraction (embeddings)**

```python
import torch

emb = pipeline("feature-extraction", model="google-bert/bert-base-uncased")

out  = torch.tensor(emb("Hello world"))     # (1, tokens, 768): one vector per token
sent = out.mean(dim=1)                      # (1, 768): a simple sentence vector
```

How it works: the output is the last hidden state with shape (batch, tokens, hidden_size); there is no head on top. For a single-sentence input, mean pooling over tokens is fine. For a padded batch, pool with the attention mask, because a plain mean also averages the padding vectors and gives a wrong vector for the shorter sentences. Note 04 shows both.

---

## **Pipelines that no longer exist**

Removed in v5: `summarization`, `translation` (and `translation_XX_to_YY`), `text2text-generation`, `question-answering`, and `visual-question-answering`. Also gone: `image-to-text` (use `image-text-to-text`) and `conversational` (removed earlier; use `text-generation` with messages).

| Old call | Replace with |
|---|---|
| `pipeline("summarization")` | a chat model prompted to summarize, or a seq2seq model with `generate()` |
| `pipeline("translation_en_to_fr")` | a chat model, or MarianMT or NLLB with `generate()` |
| `pipeline("text2text-generation", model="google/flan-t5-base")` | `AutoModelForSeq2SeqLM` plus `generate()` |
| `pipeline("question-answering")` | `AutoModelForQuestionAnswering`: argmax over the start and end logits, then decode the span between them |
| `pipeline("visual-question-answering")` | `pipeline("image-text-to-text")` with the question in the message content |
| `pipeline("image-to-text")` | `pipeline("image-text-to-text")` |
| `pipeline("conversational")` and `Conversation` | `pipeline("text-generation")` with a messages list |

If you are following an old tutorial that needs a removed pipeline, make a separate environment and install the Transformers release that tutorial was written for. Do not downgrade the main environment.

### **Option 1: a chat model through `text-generation`**

```python
def summarize_with_chat(chat_pipe, text, sentences=1, max_new_tokens=120):
    """Summarize `text` with a chat model. Returns the summary string."""
    messages = [{
        "role": "user",
        "content": f"Summarize the following text in {sentences} sentence(s).\n\n{text}",
    }]
    out = chat_pipe(messages, max_new_tokens=max_new_tokens, do_sample=False)
    return out[0]["generated_text"][-1]["content"].strip()


def translate_with_chat(chat_pipe, text, target_language, max_new_tokens=200):
    """Translate `text` into `target_language` with a chat model."""
    messages = [{
        "role": "user",
        "content": f"Translate into {target_language}. Reply with the translation only.\n\n{text}",
    }]
    out = chat_pipe(messages, max_new_tokens=max_new_tokens, do_sample=False)
    return out[0]["generated_text"][-1]["content"].strip()
```

### **Option 2: a seq2seq model called directly**

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def summarize_with_seq2seq(text, model_id="google/flan-t5-base", max_new_tokens=80):
    """Summarize with an encoder-decoder model. Loads the model on every call; cache it in real code."""
    tok   = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype="auto")
    inputs = tok("summarize: " + text, return_tensors="pt", truncation=True)
    ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return tok.decode(ids[0], skip_special_tokens=True)


def translate_with_nllb(text, src="eng_Latn", tgt="hin_Deva",
                        model_id="facebook/nllb-200-distilled-600M", max_new_tokens=200):
    """Translate with NLLB. Language codes are NLLB-style (eng_Latn, hin_Deva, fra_Latn ...)."""
    tok   = AutoTokenizer.from_pretrained(model_id, src_lang=src)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype="auto")
    inputs = tok(text, return_tensors="pt")
    ids = model.generate(**inputs, forced_bos_token_id=tok.convert_tokens_to_ids(tgt),
                         max_new_tokens=max_new_tokens)
    return tok.decode(ids[0], skip_special_tokens=True)
```

**Notes:**
- Helsinki-NLP MarianMT models use short codes (`en`, `hi`) and need no `forced_bos_token_id`. NLLB uses codes like `hin_Deva` and does.
- The `summarize:` prefix is the T5 convention. BART models need no prefix.
- Both helpers load a model on every call to stay short. Lab 01 loads once and reuses it.

### **Option 3: question answering with `AutoModelForQuestionAnswering`**

```python
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

tok   = AutoTokenizer.from_pretrained("deepset/roberta-base-squad2")
model = AutoModelForQuestionAnswering.from_pretrained("deepset/roberta-base-squad2")

question = "What is the capital of France?"
context  = "France is in Western Europe. Its capital is Paris, the largest city."

inputs = tok(question, context, return_tensors="pt")

with torch.no_grad():
    out = model(**inputs)

# ── argmax over the start and end logits, then decode that span ──

start  = int(torch.argmax(out.start_logits, dim=-1)[0])
end    = int(torch.argmax(out.end_logits, dim=-1)[0])
answer = tok.decode(inputs["input_ids"][0][start:end + 1])
print("answer:", answer)
```

A production version also clamps `end` to be at least `start` and picks the best valid span instead of two independent argmaxes.

---

## **Vision tasks**

```python
from PIL import Image

img = Image.open("../outputs/street.png")        # a file, a PIL image, or a URL all work

# ── classification ──────────────────────────────────────────────────────────
pipeline("image-classification", model="google/vit-base-patch16-224")(img, top_k=5)

# ── detection: boxes in pixel coordinates ───────────────────────────────────
det = pipeline("object-detection", model="facebook/detr-resnet-50")
det(img, threshold=0.9)       # [{'label', 'score', 'box': {'xmin','ymin','xmax','ymax'}}]

# ── segmentation: one PIL mask per segment ──────────────────────────────────
seg = pipeline("image-segmentation", model="nvidia/segformer-b5-finetuned-ade-640-640")
seg(img)                      # [{'label', 'score', 'mask'}]; subtask= applies to models that support it

# ── zero-shot classification and detection ──────────────────────────────────
pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")(
    img, candidate_labels=["car", "bicycle", "bus"])
pipeline("zero-shot-object-detection", model="google/owlvit-base-patch32")(
    img, candidate_labels=["car", "person"])

# ── depth ───────────────────────────────────────────────────────────────────
res = pipeline("depth-estimation", model="Intel/dpt-large")(img)
res["depth"]                  # a PIL image; res["predicted_depth"] is the raw tensor
```

Segmentation types: **semantic** labels every pixel by class, **instance** separates objects of the same class, **panoptic** does both. Which one a pipeline returns depends on the model.

---

## **Audio tasks**

```python
# ── speech to text ──────────────────────────────────────────────────────────
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device_map="auto")

asr("../outputs/speech.wav")                                        # {'text': '...'}
asr("../outputs/speech.wav", return_timestamps=True)                # adds 'chunks'
asr("../outputs/speech.wav", return_timestamps="word")
asr("../outputs/speech.wav", generate_kwargs={"language": "hindi", "task": "transcribe"})
asr("../outputs/speech.wav", generate_kwargs={"task": "translate"}) # speech in any language to English text

# ── long audio: process in chunks with overlap ──────────────────────────────
asr("../outputs/long.mp3", chunk_length_s=30, stride_length_s=5, batch_size=8)

# ── audio classification ────────────────────────────────────────────────────
pipeline("audio-classification", model="superb/wav2vec2-base-superb-ks")("../outputs/clip.wav", top_k=5)
```

| Whisper size | Use |
|---|---|
| `tiny`, `base` | fast checks, weak on noisy audio |
| `small` | good default on a T4 |
| `medium`, `large-v3` | best accuracy; `large-v3` in fp16 is tight on 16 GB |

### **text-to-speech**

```python
import soundfile as sf

tts = pipeline("text-to-speech", model="microsoft/speecht5_tts")

# SpeechT5 needs a speaker embedding (an x-vector)
import torch
from datasets import load_dataset
xvectors = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
speaker  = torch.tensor(xvectors[7306]["xvector"]).unsqueeze(0)

speech = tts("Hello, this is a test.", forward_params={"speaker_embeddings": speaker})
sf.write(OUT / "speecht5_short.wav", speech["audio"], speech["sampling_rate"])
```

If `load_dataset` fails with "Dataset scripts are no longer supported", see note 04 of Stage 00 for the Parquet fix. Models that do not need a speaker embedding (for example `facebook/mms-tts-eng`) avoid the problem.

---

## **Multimodal tasks**

```python
# ── image and text in, text out (replaces image-to-text and captioning) ─────
vlm = pipeline("image-text-to-text", model="HuggingFaceTB/SmolVLM-Instruct", device_map="auto")

messages = [{"role": "user", "content": [
    {"type": "image", "url": "https://example.com/cat.jpg"},
    {"type": "text",  "text": "Describe this image in one sentence."},
]}]
out = vlm(text=messages, max_new_tokens=60)
print(out[0]["generated_text"][-1]["content"])

# ── visual question answering through image-text-to-text ────────────────────
messages = [{"role": "user", "content": [
    {"type": "image", "url": "https://example.com/car.jpg"},
    {"type": "text",  "text": "What colour is the car?"},
]}]
out = vlm(text=messages, max_new_tokens=60)
print(out[0]["generated_text"][-1]["content"])

# ── document question answering ─────────────────────────────────────────────
pipeline("document-question-answering", model="impira/layoutlm-document-qa")(
    image="../outputs/invoice.png", question="What is the total amount?")
```

The exact message format and argument names for `image-text-to-text` differ between model families. Check the model card and the pipeline docs for your installed version. The SmolVLM id above is from memory and is confirmed in lab 04.

---

## **Large inputs**

### **Iterate over a dataset**

```python
from datasets import load_dataset
from transformers.pipelines.pt_utils import KeyDataset

ds  = load_dataset("stanfordnlp/imdb", split="test[:200]")
clf = pipeline("text-classification",
               model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

# KeyDataset feeds one column lazily, so the whole dataset never sits in memory
preds = [r for r in clf(KeyDataset(ds, "text"), batch_size=16, truncation=True)]
```

### **Long text for classification**

Pipelines do not truncate by default for every task. Pass `truncation=True` (and, if needed, `max_length`) for classification. For text longer than the model limit, split by tokens, not words:

```python
def chunk_by_tokens(text, tokenizer, max_tokens=500, overlap=50):
    """Split `text` into chunks of at most `max_tokens` tokens, overlapping by `overlap` tokens."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    step = max_tokens - overlap
    chunks = []
    for start in range(0, len(ids), step):
        window = ids[start:start + max_tokens]
        chunks.append(tokenizer.decode(window))
        if start + max_tokens >= len(ids):
            break
    return chunks
```

Word counts and token counts differ. The old `chunk_text` helper split by words and could still exceed the model limit.

### **Save a pipeline**

```python
clf.save_pretrained(OUT / "my-pipeline")          # model, tokenizer, and config in one folder
clf2 = pipeline("text-classification", model=str(OUT / "my-pipeline"))
```

---

## **Pitfalls**

| Symptom | Cause | Fix |
|---|---|---|
| `KeyError: "Unknown task summarization"` and a list of tasks | pipeline removed in v5 | use the replacements above; check `get_supported_tasks()` |
| `KeyError` on `question-answering` or `visual-question-answering` | pipeline removed in v5 | use `AutoModelForQuestionAnswering` or `image-text-to-text` as shown above |
| warning or error about `torch_dtype` | renamed | use `dtype=` |
| error about `device` and `device_map` together | both passed | pass only one |
| pipeline runs on GPU when you expected CPU | v5 picks the first accelerator when `device` is unset | pass `device="cpu"` |
| slower with `batch_size` set | CPU, or long inputs | time it; keep `batch_size=1` on CPU |
| `fill-mask` returns nothing useful | wrong mask token | read `pipe.tokenizer.mask_token` |
| out of memory on a T4 | model too large in fp16 | smaller model, `dtype=torch.float16`, or 4-bit (note 04) |
| NER entities split into pieces | no aggregation | `aggregation_strategy="simple"` |

---

## **Lab map**

| Lab | Covers | Old notebook it replaces |
|---|---|---|
| `01_pipelines_text` | task inventory diff, text tasks, removed-pipeline replacements, batch timing | `05-transformer-pipeline`, `05-transformers-next` |
| `02_pipelines_vision` | classification, detection, segmentation, depth, zero-shot | `05-transformers-vision`, `05-vision-next` |
| `03_pipelines_audio` | ASR with timestamps and long audio, audio classification, text-to-speech | `06-transformers-audio`, `06-transformers-audio-next` |
| `04_pipelines_multimodal` | image-text-to-text (including visual questions), document QA | `07-transformers-multimodel`, `07-transformers-multimodel-tasks` |

In lab 01, each text task gets a short pipeline cell, followed by an explained cell that rebuilds the same output by hand with the tokenizer and model.

Each lab saves its findings (what ran, what failed, timings) to `02_core_stack/results/` and large outputs to `02_core_stack/outputs/`.
