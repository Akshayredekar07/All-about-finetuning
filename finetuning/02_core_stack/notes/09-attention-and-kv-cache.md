# **09 – Attention and the KV Cache**

How self-attention works, why generation uses a key-value cache, how much memory the cache needs, and the attention backends.

Lab: `15_attention_and_kv_cache`. Read notes 02 (the mask), 04 (loading), and 06 (generation) first.

## **What you will learn**

- Scaled dot-product attention with a small worked example
- Multi-head, causal masking, grouped-query attention
- Why the KV cache exists and how big it gets
- Attention backends and when to use each

---

## **1. Scaled dot-product attention**

Each token makes a query $Q$, key $K$, and value $V$ vector.

The scaled dot-product attention formula is:

$$
	ext{Attention}(Q,K,V)
= \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
$$

$M$ is the mask: $0$ where a token may look, and $-\infty$ where it may not.

### **Worked example (2 tokens, $d_k=2$)**

$$
Q = \begin{bmatrix}1&0\\0&1\end{bmatrix}
$$

$$
K = \begin{bmatrix}1&0\\1&1\end{bmatrix}
$$

$$
V = \begin{bmatrix}1&2\\3&4\end{bmatrix}
$$

The scores are:

$$
QK^\top = \begin{bmatrix}1&1\\0&1\end{bmatrix}
$$

Dividing by $\sqrt{2}\approx1.414$ gives:

$$
\frac{QK^\top}{\sqrt{2}}
= \begin{bmatrix}0.707&0.707\\0&0.707\end{bmatrix}
$$

The softmax of row 1 is:

$$
[0.5, 0.5]
$$

For row 2:

$$
e^0 = 1
$$

$$
e^{0.707} \approx 2.028
$$

$$
1 + 2.028 = 3.028
$$

$$
[0.330, 0.670]
$$

The output row 1 is:

$$
0.5[1,2] + 0.5[3,4] = [2,3]
$$

The output row 2 is:

$$
0.330[1,2] + 0.670[3,4] = [2.34,3.34]
$$

Each output is a weighted average of value vectors; the weights say how much each token attends to the others.

---

## **2. Complete implementation**

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """Multi-head causal self-attention. Input (batch, seq, d_model); optional padding mask (batch, seq)."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d_k = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, attention_mask=None):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, T, self.h, self.d_k).transpose(1, 2) for t in (q, k, v))   # (B, h, T, d_k)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)                           # (B, h, T, T)

        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))        # token i sees j <= i
        scores = scores.masked_fill(~causal, float("-inf"))
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask[:, None, None, :] == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        y = (weights @ v).transpose(1, 2).reshape(B, T, -1)                             # merge heads
        return self.out(y)
```

Cost: the score matrix is $T \times T$ per head, so compute and memory grow with the square of the sequence length, $O(T^2)$. Padding on the left plus a causal mask never leaves a row with no visible key, because each real token can see itself.

| Variant | Idea |
|---|---|
| Multi-head (MHA) | each head has its own K and V |
| Multi-query (MQA) | all heads share one K and V |
| Grouped-query (GQA) | heads share K and V in groups; the usual modern choice |

GQA shrinks the KV cache by a factor of $n_{\text{heads}}/n_{\text{kv heads}}$ with a small quality cost.

---

## **3. Why a KV cache**

To generate token $t+1$, the model needs the $K$ and $V$ of **all earlier tokens**. Without a cache it recomputes them at every step; with a cache it stores them and computes only the new token's $Q$, $K$, and $V$.

Prompt of $100$ tokens, $50$ new tokens.
The prefill pass over the prompt produces the first new token.
Each later step adds one token.

| | Tokens processed in total |
|---|---|
| Without cache | $100 + 101 + 102 + \cdots + 149 = 6{,}225$ (every step reprocesses everything) |
| With cache | $100 + 49 = 149$ (prefill plus one token per later step) |

Cost: memory. Cache size:

$$\text{bytes}=2\times L\times n_{\text{kv}}\times d_{\text{head}}\times T\times B\times b$$

(2 for $K$ and $V$, $L$ layers, $n_{\text{kv}}$ KV heads, $d_{\text{head}}$ head size, $T$ tokens, $B$ batch, and $b$ bytes per value.)

### **Worked example**

A model has:

$$
L = 32
$$

$$
n_{\text{kv}} = 8
$$

$$
d_{\text{head}} = 128
$$

$$
b = 2 \quad \text{(bf16)}
$$

$$
T = 4{,}096, \quad B = 1
$$

Substituting these values into the cache-size formula:

$$
2 \times 32 \times 8 \times 128 \times 4{,}096 \times 1 \times 2
$$

$$
= 536{,}870{,}912 \text{ bytes}
$$

$$
= 0.5 \text{ GiB}
$$

At $T=32{,}768$, the cache is $4$ GiB.
At batch size $B=8$ and $T=32{,}768$, it is $32$ GiB, more than the weights of many models.
Long context and large batches are limited by the cache, not the weights.

```python
def kv_cache_bytes(config, seq_len, batch=1, bytes_per_value=2):
    """Estimate KV cache size from a Transformers config."""
    n_kv  = getattr(config, "num_key_value_heads", config.num_attention_heads)
    d_head = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    return 2 * config.num_hidden_layers * n_kv * d_head * seq_len * batch * bytes_per_value
```

Ways to reduce it: GQA models, a quantized or offloaded cache (check the generation docs of your version), shorter context, smaller batch.

### **Seeing the cache in generate**

```python
import time
for use_cache in (True, False):
    t0 = time.time()
    model.generate(**enc, max_new_tokens=100, do_sample=False, use_cache=use_cache)
    print(use_cache, round(time.time() - t0, 2), "s")
```

Expect the no-cache run to be clearly slower, and the gap to grow with output length.

---

## **4. Attention backends**

| Backend | Setting | Notes |
|---|---|---|
| eager | `attn_implementation="eager"` | plain; needed for `output_attentions=True` |
| SDPA | `"sdpa"` | PyTorch fused kernels, a safe default |
| FlashAttention-2 | `"flash_attention_2"` | fastest on supported GPUs; needs the package, fp16 or bf16 |

FlashAttention computes the same result but does not store the full $T \times T$ score matrix, so memory for attention scores grows linearly, $O(T)$, instead of quadratically, $O(T^2)$. Check that outputs match the eager backend on a short prompt (small numeric differences are normal).

---

## **5. Looking at attention weights**

```python
model = AutoModel.from_pretrained("google-bert/bert-base-uncased", attn_implementation="eager")
out = model(**tok("The cat sat on the mat", return_tensors="pt"), output_attentions=True)
out.attentions[0].shape        # (batch, heads, seq, seq) for layer 0
```

Attention maps are a clue about model behaviour, not a proof of why it made a decision.

---

## **Pitfalls**

| Symptom | Cause | Fix |
|---|---|---|
| `output_attentions` returns `None` | fused backend | load with `eager` |
| NaN in attention | a row where every key is masked | keep at least one visible key |
| out of memory at long context | KV cache or $T^2$ scores | smaller batch, shorter context, flash or sdpa, quantized cache |
| slow generation | `use_cache=False` | leave it on |
| outputs differ slightly between backends | different kernels, same math | compare with a tolerance |
| huge cache estimate | MHA model | a GQA model uses $n_{\text{heads}}/n_{\text{kv}}$ times less |

---

## **Lab map**

| Lab | Covers |
|---|---|
| `15_attention_and_kv_cache` | the 2-token example by hand and in code, `SelfAttention` with causal and padding masks, cache timing with and without, `kv_cache_bytes` on a real config, backend comparison |
