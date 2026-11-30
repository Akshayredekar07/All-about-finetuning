# **06 – Text Generation**

How a causal language model turns logits into text: greedy, beam, sampling, `generate()` settings, chat generation, streaming, batching, and common failures.

Replaces the generation half of the old `phase1_part4_trainer_part5_generation.md` and the notebook `14-gpt2-clm-generation`. Lab: `12_text_generation`. Read notes 02 and 04 first.


## **What you will learn**

- How one next-token step works (logits, softmax, choose)
- Greedy, beam search, temperature, top-k, top-p, repetition control
- Every `generate()` argument that matters, and `GenerationConfig`
- Chat prompts, stopping, slicing off the prompt, left padding for batches, streaming

---

## **Setup**

Run the shared setup cell from note 01. Then:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name  = "Qwen/Qwen3-4B-Instruct-2507"        # placeholder; set the final model in configs/models.yaml
tok   = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype="auto", device_map="auto").eval()
print(model.generation_config)
```

For a quick CPU test use `openai-community/gpt2`.

---

## **1. One generation step**

The model outputs logits `(batch, seq, vocab)`. Only the **last position** predicts the next token.

```python
enc = tok("The capital of France is", return_tensors="pt").to(model.device)
with torch.no_grad():
    logits = model(**enc).logits[:, -1, :]          # (1, vocab)
probs = torch.softmax(logits, dim=-1)
top = torch.topk(probs, 5)
print([(tok.decode(int(i)), round(float(p), 3)) for p, i in zip(top.values[0], top.indices[0])])
```

Generation repeats this: choose a token, append it, run again (with a KV cache, note 09, only the new token is processed).

### **Worked softmax with temperature**

Logits `[2.0, 1.0, 0.0]`.

| Temperature | Scaled logits | Probabilities |
|---|---|---|
| 1.0 | 2.0, 1.0, 0.0 | 0.665, 0.245, 0.090 |
| 0.5 | 4.0, 2.0, 0.0 | 0.867, 0.117, 0.016 |
| 2.0 | 1.0, 0.5, 0.0 | 0.506, 0.307, 0.186 |

Check at T=1: e² = 7.389, e¹ = 2.718, e⁰ = 1, sum 11.107, so 0.665, 0.245, 0.090. Low temperature sharpens, high flattens. Rule: `p_i = exp(z_i / T) / Σ exp(z_j / T)`.

---

## **2. Decoding strategies**

| Strategy | Setting | Behaviour | Use |
|---|---|---|---|
| Greedy | `do_sample=False` | always the top token; repeats and loops | quick tests, deterministic output |
| Beam search | `num_beams=4` | keeps the best N sequences by total log-probability | translation, summarization with a seq2seq model |
| Sampling | `do_sample=True, temperature=0.7` | draws from the distribution | chat, creative text |
| Top-k | `top_k=50` | sample among the k best tokens | trims the tail |
| Top-p (nucleus) | `top_p=0.9` | smallest set of tokens whose probability sums to at least p | adapts to the shape of the distribution |
| Min-p | `min_p=0.05` | drop tokens below 5% of the top token's probability | newer alternative to top-p |

Top-p worked example: probabilities sorted `0.50, 0.25, 0.15, 0.06, 0.04`. With `top_p=0.9`, cumulative = 0.50, 0.75, 0.90, so the first three tokens stay (renormalized: 0.556, 0.278, 0.167) and the last two are dropped.

Beam search favours short, safe, repetitive text for open chat. Prefer sampling there.

Reproducible sampling: `torch.manual_seed(42)` before `generate`, or pass a seed through your sampling setup.

---

## **3. `generate()` arguments**

Complete working call:

```python
def generate_text(prompt, max_new_tokens=100, **gen_kwargs):
    """Generate a continuation and return only the new text (the prompt is sliced off)."""
    enc = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            **gen_kwargs,
        )
    new_tokens = out[0, enc["input_ids"].shape[1]:]          # drop the prompt
    return tok.decode(new_tokens, skip_special_tokens=True)

print(generate_text("Once upon a time", do_sample=True, temperature=0.8, top_p=0.9))
```

| Argument | Meaning |
|---|---|
| `max_new_tokens` | tokens to add. Prefer this to `max_length`, which counts the prompt |
| `min_new_tokens` | block early stopping |
| `do_sample`, `temperature`, `top_k`, `top_p`, `min_p` | sampling controls (temperature does nothing when `do_sample=False`) |
| `num_beams`, `length_penalty`, `early_stopping` | beam search |
| `repetition_penalty` | above 1 discourages repeated tokens (1.1 to 1.3) |
| `no_repeat_ngram_size` | forbids repeating any n-gram |
| `num_return_sequences` | several outputs; needs sampling or beams at least that large |
| `eos_token_id`, `stop_strings` | when to stop (`stop_strings` also needs `tokenizer=tok` passed to `generate`) |
| `bad_words_ids`, `logits_processor` | block or reshape tokens |
| `use_cache` | KV cache, on by default |
| `return_dict_in_generate=True, output_scores=True` | get per-step scores |

### **Reusable settings**

```python
from transformers import GenerationConfig

cfg = GenerationConfig(max_new_tokens=128, do_sample=True, temperature=0.7, top_p=0.9)
out = model.generate(**enc, generation_config=cfg)
cfg.save_pretrained("../outputs/my-gen-config")
```

Settings passed to `generate()` override the config. A warning about invalid flags (for example `temperature` with `do_sample=False`) means a setting is being ignored.

---

## **4. Chat generation**

```python
def chat(messages, max_new_tokens=256, **gen_kwargs):
    """Run one chat turn and return the assistant's reply text."""
    enc = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, **gen_kwargs)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

print(chat([{"role": "user", "content": "Explain KV cache in two sentences."}]))
```

Keep the history in `messages` and append the reply as `{"role": "assistant", ...}` for multi-turn chat. The context window limits how long it can grow. Some models add reasoning text before the answer; check the model card for how to turn that off.

---

## **5. Batches and padding**

```python
tok.padding_side = "left"                       # decoder-only models
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

prompts = ["The sky is", "In 1969, humans"]
enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
out = model.generate(**enc, max_new_tokens=20)
replies = tok.decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)   # list in v5
```

With right padding the model continues from pad tokens (note 02). Always pass the full `enc`, so the attention mask goes in too.

---

## **6. Streaming**

```python
from transformers import TextStreamer
streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
model.generate(**enc, max_new_tokens=100, streamer=streamer)
```

For a web app use `TextIteratorStreamer` with `generate` in a background thread.

---

## **7. Seq2seq generation (replaces summarization and translation pipelines)**

```python
from transformers import AutoModelForSeq2SeqLM
t5_tok = AutoTokenizer.from_pretrained("google-t5/t5-small")
t5     = AutoModelForSeq2SeqLM.from_pretrained("google-t5/t5-small")
enc = t5_tok("summarize: " + long_text, return_tensors="pt", truncation=True, max_length=512)
ids = t5.generate(**enc, max_new_tokens=60, num_beams=4)
print(t5_tok.decode(ids[0], skip_special_tokens=True))
```

Note 01 shows the chat-model and NLLB alternatives.

---

## **8. Perplexity**

Perplexity is `exp(mean negative log-likelihood per token)`. Worked: token probabilities `0.5, 0.25, 0.125` give NLL = 0.693, 1.386, 2.079, mean 1.386, and exp(1.386) = 4.0. The model is as uncertain as a fair 4-way choice. Lower is better. Note 07 computes it on a dataset.

```python
def perplexity(text):
    enc = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        loss = model(**enc, labels=enc["input_ids"]).loss      # mean NLL per predicted token
    return float(torch.exp(loss))
```

---

## **Pitfalls**

| Symptom | Cause | Fix |
|---|---|---|
| output repeats the prompt | decoded the full sequence | slice off `input_ids.shape[1]` tokens |
| endless repetition | greedy decoding | sampling, `repetition_penalty`, `no_repeat_ngram_size` |
| temperature has no effect | `do_sample=False` | set `do_sample=True` |
| nonsense for short prompts in a batch | right padding | `padding_side="left"` |
| warning about pad token | none set | `pad_token_id=tok.eos_token_id` |
| output ends mid-sentence | `max_new_tokens` too small | raise it |
| chat reply ignores the instruction format | hand-written prompt | `apply_chat_template` |
| out of memory on long output | KV cache grows with length | shorter outputs, quantization, note 09 |

---

## **Lab map**

| Lab | Covers | Old notebook |
|---|---|---|
| `12_text_generation` | one-step logits and top-5, temperature table, greedy vs beam vs sampling, the helper functions above, batching, streaming, T5 summary, perplexity | `14-gpt2-clm-generation` |

Result to save: `results/generation_settings.md` with the same prompt under five settings.