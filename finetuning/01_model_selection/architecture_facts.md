# **Architecture Facts: Dense, MoE, Looped and Hybrid Attention**

How a model is built decides how much memory it needs and how fast it runs. This note covers four designs, each with numbers you can check: dense, mixture of experts (MoE), looped layers and hybrid attention. Model names and figures come from each model card as recorded in the source notes. Section 8 says which numbers are from model cards and which are my estimates.

### **Start here**

Read sections 0 to 9 first. They need only multiplication and division. Section 10 holds the heavier math (formulas, derivations, extra tables) and is optional on a first read. Nothing in sections 0 to 9 depends on it.

The whole note in four lines:
- Dense: every weight works on every token.
- MoE: a router picks a few experts per token. Memory follows the whole model, compute follows the active part.
- Looped: the same layers run more than once. More compute, same weights.
- Hybrid attention: only a few layers keep a full cache, so long context needs less memory.

### **0. The three costs every design changes**

| Cost | What it is | Grows with | Which design changes it |
|---|---|---|---|
| Weights memory | Every stored parameter | Total parameters | MoE raises it, looped layers do not |
| Compute per token | Arithmetic for one token | Active parameters and passes | MoE lowers it, looped layers raise it |
| Runtime memory | KV cache when generating, activations when training | Context length, passes, batch size | Hybrid attention lowers the cache, loops raise training activations |

$$
\text{GPU memory} \approx \text{weights} + \text{KV cache} + \text{activations and overhead}
$$

```mermaid
flowchart TD
    A["How is the model built?"] --> B["Dense"]
    A --> C["Mixture of experts"]
    A --> D["Looped layers"]
    A --> E["Hybrid attention"]
    B --> B1["All parameters work on every token"]
    C --> C1["A router picks a few experts per token"]
    D --> D1["Some layers run more than once"]
    E --> E1["Few layers keep a full attention cache"]
```

### **1. Terms in plain words**

| Term | Plain meaning |
|---|---|
| Parameter | A learned number stored in the model |
| Layer | One processing stage of the model |
| Token | A piece of text the model reads |
| Dense | All parameters are used for every token |
| MoE | Many small expert networks, only a few used per token |
| Expert | One of the small networks inside an MoE layer |
| Router | Small network that scores experts and picks the best ones |
| Top-$K$ | Pick the $K$ highest-scoring experts |
| Active parameters | Parameters actually used for one token |
| Total parameters | All parameters stored in the model |
| Attention | How each token reads information from other tokens |
| KV cache | Saved keys and values of earlier tokens, reused while generating |
| Context length | How many tokens the model can see at once |
| Sliding window | Each token looks only at the last $W$ tokens |
| Linear attention | Keeps one fixed-size summary instead of a per-token cache |
| Gated DeltaNet | A linear attention design with a fade gate and an erase-and-write step |
| GQA | Grouped-query attention: several query heads share fewer key-value heads, so the cache is smaller |
| Loop | Running the same layers more than once |
| FLOPs, GFLOPs | Count of arithmetic operations, GFLOPs is one billion |
| Activation | Result a layer produces, kept during training for the backward pass |
| Backward pass | The step that computes how to update the weights |
| Prefill and decode | Prefill reads the prompt, decode generates one token at a time |
| bf16 | 16-bit number, 2 bytes per value |

### **2. Side by side**

| Property | Dense | MoE | Looped | Hybrid attention |
|---|---|---|---|---|
| What is stored | All weights | All experts plus shared parts | Looped block once | All weights, few full-attention layers |
| What computes per token | All weights | Shared parts plus top-$K$ experts | Every pass of every layer | Same as the base model |
| What grows with context | Full cache in every layer | Same as base | Same or more, see 5.5 | Cache only in a few layers |
| Example here | Muse Glimmer 29.6B | Inkling 2 Mini 26.4B total | Inkling 2 Mini, 24 stored layers | Muse Glimmer, Qwen3.8-27B |
| Main risk | Large compute | Large memory, tool support gaps | Training activation memory | Planning memory from weights alone |

### **3. Dense models**

#### **3.1 How it works**

A dense model uses every parameter for every token. Send one token and all weights in every layer take part, so active parameters equal total parameters. Memory and compute follow the same number, which makes planning simple.

| Model | Type | Parameters |
|---|---|---|
| Muse Glimmer | Dense | about 29.6B |

#### **3.2 Worked example: Muse Glimmer**

Weight memory is parameters times bytes per parameter. Compute per token is about 2 times active parameters.

| Step | Calculation | Result |
|---|---|---|
| 1. Weights at bf16 | $29.6\text{B} \times 2\text{ bytes}$ | 59.2 GB |
| 2. Weights at 4 bit | $29.6\text{B} \times 0.5\text{ bytes}$ | 14.8 GB |
| 3. Compute per token | $2 \times 29.6\text{B}$ | 59.2 GFLOPs |

$$
\boxed{\text{Glimmer: about 59.2 GB at bf16 and 59.2 GFLOPs per token}}
$$

The 4 bit figure ignores small extras the format adds, so treat it as a minimum.

#### **3.3 Inside a dense model: every component**

Structure of MiniMind, a dense model. Data flows in this order: text, tokenizer encoder, input embedding, $K$ transformer layers, final RMSNorm, linear, softmax, tokenizer decoder, text.

| Component | What it does |
|---|---|
| Tokenizer encoder | Turns text into token ids |
| Input embedding | Turns each token id into a vector |
| Transformer layer $k$ | One block made of a GQA block and an FFN block. $K$ of these are stacked, each with its own weights |
| RMSNorm | Rescales a vector to a steady size so training stays stable. Used before each block and once at the end |
| GQA block | Lets each token read earlier tokens (grouped-query attention) |
| Linear (in GQA) | One projection that produces $Q$, $K'$ and $V'$ |
| $Q$, $K'$, $V'$ | Query, key and value. $K'$ and $V'$ have fewer heads than $Q$, which is what makes it grouped-query and shrinks the KV cache |
| RoPE | Adds position information to $Q$ and $K'$ by rotating them |
| Repeat | Copies the $K'$ and $V'$ heads so they match the number of $Q$ heads (my reading of the R circles) |
| Mask | Adds minus infinity to future positions so a token cannot see later tokens |
| Softmax (in GQA) | Turns scores into attention weights that sum to 1 |
| $\text{Weights} \times V$ | Mixes the value vectors using those weights |
| Linear (output) | Projects the attention result back to the model size |
| Residual add | Adds the block input back to its output, so information and training signal can skip the block |
| FFN block | Processes each token on its own after attention |
| Linear up and gate | Two parallel projections of the same input. The up and gate names are my labels for the usual SwiGLU layout |
| SiLU | Smooth activation applied to the gate branch |
| Element-wise multiply | Gate branch scales the up branch value by value |
| Linear down | Projects back to the model size |
| Dropout | Randomly zeroes values during training to reduce overfitting. Does nothing at inference |
| Final Linear | Turns each vector into one score per word in the vocabulary |
| Final Softmax | Turns those scores into next-token probabilities |
| Tokenizer decoder | Turns the chosen token id back into text |

Every one of these components runs for every token, which is what makes the model dense. A standard MoE model keeps the attention block and replaces only the FFN block with routed experts.

The $K$ in the image is the number of layers and is unrelated to $K'$ (key). Stacked dense layers each have separate weights. A looped model reuses the same weights, which is the difference from section 5.

### **4. Mixture of experts**

#### **4.1 How it works**

Each MoE layer holds many small expert blocks. A router scores them for each token and the top $K$ run. The rest sit idle for that token but stay in memory, because the next token may need any of them.

Analogy: a company with 128 employees, each with a different skill. A manager (the router) picks the 8 best for each task (the token). Real experts are network blocks, not people with human-like skills, so the analogy is only a picture.

```mermaid
flowchart TD
    T["Input token"] --> R["Router scores 128 experts"]
    R --> S["Pick top 8"]
    S --> E1["Expert A"]
    S --> E2["Expert B"]
    S --> E3["... 8 selected"]
    E1 --> C["Weighted sum of expert outputs"]
    E2 --> C
    E3 --> C
    C --> O["Layer output"]
```

#### **4.2 Key facts for Inkling 2 Mini**

The router scores every expert for a token and the 8 best run. Their outputs are added together to form the layer output.

| Fact for Inkling 2 Mini | Value |
|---|---|
| Experts per layer | 128 |
| Experts picked per token | 8 |
| Total parameters | 26.4B |
| Active parameters | about 3.4B |

#### **4.3 Worked example: how much works per token**

| Step | Calculation | Result |
|---|---|---|
| 1. Share of experts picked | $\frac{8}{128}$ | 6.25% |
| 2. Share of all parameters active | $\frac{3.4}{26.4}$ | 12.9% |

$$
\boxed{\text{About 13\% of the stored parameters work on each token}}
$$

The second share is higher because attention layers, embeddings and other shared parts run for every token. Only the experts are picked.

#### **4.4 What it means for memory and speed**

$$
\text{memory} \propto N_{\text{total}} \qquad \text{compute per token} \approx 2 \times N_{\text{active}}
$$

| Step | Calculation | Result |
|---|---|---|
| 1. Weights at bf16 | $26.4\text{B} \times 2\text{ bytes}$ | 52.8 GB |
| 2. Weights at 4 bit | $26.4\text{B} \times 0.5\text{ bytes}$ | 13.2 GB |
| 3. Compute without loops | $2 \times 3.4\text{B}$ | 6.8 GFLOPs |

You pay for the whole model in memory and only for the active part in compute. Generation is fast for the size, and the memory bill is still the full 26.4B. One catch: with many tokens at once, most experts get used, so the speed advantage shrinks (see 10.3).

#### **4.5 Training and fine-tuning**

- Experts are stored as 3D tensors, a stack of 2D weight matrices with one per expert. Stock transformers with bitsandbytes cannot train these experts in 4 bit for that reason. Unsloth works around it for Inkling 2 Mini. This is a tool limit, not a rule that 3D tensors cannot be compressed.
- Gemma 4 26B-A4B and the Qwen3.5 MoE models: not checked. Mark them as not checked until you test.
- General MoE training (standard practice, not from the source notes): training adds a penalty that spreads tokens evenly across experts, otherwise a few experts get most tokens.

### **5. Looped models**

#### **5.1 How it works**

A looped model stores a block of layers once and runs it several times in a row. The stored weights stay small and the model still gets depth. Stored layers and executed layer passes are different numbers.

Analogy: instead of building 36 separate units, reuse the same 12 units three times. In code, define a function once and call it three times.

```mermaid
flowchart LR
    A["Outer layers before the loop"] --> B["Middle 12 layers"]
    B -->|"pass 2 and pass 3"| B
    B --> C["Outer layers after the loop"]
```

Inkling 2 Mini has 24 stored layers and the middle 12 run three times.

#### **5.2 Worked example: layer passes**

| Step | Calculation | Result |
|---|---|---|
| 1. Layers run once | $24 - 12$ | 12 passes |
| 2. Looped layers | $12 \times 3$ | 36 passes |
| 3. Total passes | $12 + 36$ | 48 passes |

$$
\boxed{48\text{ layer passes from 24 stored layers}}
$$

#### **5.3 Active parameters with loops**

Counting the loop passes, Inkling 2 Mini has about 5.4B active parameters instead of 3.4B. The model card says each extra pass adds about 1.0B.

$$
3.4 + (2 \times 1.0) = 5.4\text{B}
$$

3.4B is without the extra passes and 5.4B counts them, so the two figures do not conflict. The card also implies the looped middle block carries about 1.0B active parameters per pass.

#### **5.4 Compute and memory compared with a dense model**

| Model | Active B | GFLOPs per token ($2 \times \text{active}$) | Weights at bf16 |
|---|---|---|---|
| Inkling 2 Mini, loops not counted | 3.4 | 6.8 | 52.8 GB |
| Inkling 2 Mini, loops counted | 5.4 | 10.8 | 52.8 GB |
| Muse Glimmer, dense | 29.6 | 59.2 | 59.2 GB |

$$
\boxed{\text{Glimmer does about 5.5 times more work per token than Inkling 2 Mini}} \qquad \frac{59.2}{10.8} \approx 5.48
$$

Without counting loops the ratio would be $\frac{59.2}{6.8} \approx 8.7$, so counting passes matters. The weight memory gap is small: $\frac{59.2}{52.8} \approx 1.12$. Inkling needs about the same memory as Glimmer but does about a fifth of the work per token.

The $2 \times \text{active}$ rule is a rough estimate. Attention work, implementation details and memory speed can change real results.

#### **5.5 Memory with loops**

- Weights follow the stored layers, so the weight formula from the memory formulas note still holds.
- During training the model keeps results from every pass for the backward step, so activation memory likely grows with the number of passes. Keep batch size 1 on tight cards.
- The source note does not cover the KV cache for loops. In general each pass produces different keys and values, so a looped full-attention layer would need its own cache per pass. This is my reasoning and is not checked for Inkling 2 Mini. Check the model card before planning long context.

### **6. Hybrid attention**

#### **6.1 Attention in one paragraph**

Attention lets each token read information from other tokens. A text-generating model can only look backward, at itself and earlier tokens. Example: in "Akshay is learning AI because he enjoys building models", attention is what links "he" back to "Akshay".

Full attention compares every token with every earlier token, so the work to read a prompt grows with the square of its length. Hybrid designs try to avoid that cost.

#### **6.2 The KV cache**

While generating, the model produces one token at a time. Without a cache it would recompute keys and values for all earlier tokens at every step. With a cache it stores them and computes only the new token.

| Step | What happens |
|---|---|
| Prefill | Compute and store $K$ and $V$ for "Akshay is learning" |
| Decode 1 | Generate "AI", reuse stored $K$ and $V$, store $K$ and $V$ for "AI" |
| Decode 2 | Generate "today", reuse four tokens of $K$ and $V$, add one more |

The cost is GPU memory. The cache grows with context length and at long context it can matter as much as the weights. It is separate from the weights.

$$
\text{cache (GB)} = \frac{2 \times L \times H_{kv} \times d \times T \times b}{10^9}
$$

| Symbol | Meaning | Example value |
|---|---|---|
| $2$ | Key plus value | $2$ |
| $L$ | Layers with full attention | $32$ |
| $H_{kv}$ | Key-value heads | $8$ |
| $d$ | Head size | $128$ |
| $T$ | Tokens in context | $32{,}768$ |
| $b$ | Bytes per value | $2$ for bf16 |

$L$ is there because each full attention layer keeps its own cache, and $T$ because every token adds entries. $H_{kv}$ is where GQA helps: fewer key-value heads means a smaller cache.

#### **6.3 Worked example with generic numbers**

These numbers are made up for learning and do not describe a real model.

| Step | Calculation | Result |
|---|---|---|
| 1. Values per token | $2 \times 32 \times 8 \times 128$ | 65,536 |
| 2. Values for 32,768 tokens | $65{,}536 \times 32{,}768$ | 2.147 billion |
| 3. Bytes at bf16 | $2.147\text{ billion} \times 2$ | 4.29 GB |
| 4. Hybrid, 1 in 4 layers full | $4.29 \times 0.25$ | 1.07 GB |

$$
\boxed{4.29\text{ GB with full attention, 1.07 GB when only 1 in 4 layers keeps a full cache}}
$$

This assumes equal layer sizes and ignores other runtime overhead. At very long context even the hybrid cache is large, so hybrid attention reduces the problem and does not remove it.

#### **6.4 Sliding window attention**

Analogy: instead of remembering every previous word, focus on the last 100. A sliding window layer looks only at the last $W$ tokens, so its cache stops growing once $T$ passes $W$. Sliding window layers still keep a cache, it is just capped.

#### **6.5 Linear attention and Gated DeltaNet**

Linear attention avoids the growing cache. Instead of storing a key and value for every earlier token, it keeps one fixed-size state and updates it as each token arrives. Full attention keeps information for every earlier token, linear attention keeps a compact running summary.

In plain words, Gated DeltaNet fades old information, erases the old value stored for a key and writes the new one. Its state is small and fixed in size, but not free: it still uses memory and adds compute.

#### **6.6 Hybrid layer mixes**

Hybrid models replace most full attention layers with cheaper ones and keep a few full layers so the model can still look across the whole context.

| Model | Layer mix | Full cache layers | Share |
|---|---|---|---|
| Muse Glimmer | 52 layers, 3 sliding window then 1 global, 2 key-value heads | 13 of 52 | 25% |
| Qwen3.8-27B | 64 layers, 3 gated DeltaNet then 1 gated attention | 16 of 64 | 25% |

The cache formula counts only full attention layers, so add sliding window caches and linear states on top. Check each model card for its real head size and window before planning memory.

### **7. Traps**

| Trap | What to do |
|---|---|
| Reading active parameters as memory | Use total parameters for memory |
| Assuming only selected experts are loaded | All experts must be available |
| Reading 3.4B and 5.4B as a conflict | 3.4B is without loops, 5.4B counts loop passes |
| Assuming loops add weights | They reuse the same weights |
| Assuming 4 bit expert training works everywhere | Test each MoE model, only Inkling is confirmed |
| Planning long context from weights alone | Add the attention cache |
| Treating the KV cache as part of the weights | It is separate runtime memory |
| Saying sliding window has no cache | It has a cache, capped at the window size |
| Saying hybrid or linear attention removes all cache | Hybrid cuts full-attention cache, linear keeps a fixed state |
| Forgetting loops raise training activations | Keep batch size 1 and watch peak memory |
| Assuming more active parameters means proportionally slower | Speed also depends on hardware, memory speed and batch size |

### **8. Where the numbers come from**

| Kind | Items |
|---|---|
| Model cards, as recorded in the source notes | Muse Glimmer 29.6B dense, 52 layers, 3 sliding then 1 global, 2 key-value heads. Inkling 2 Mini 26.4B total, 3.4B active, 128 experts, 8 picked, 24 stored layers, middle 12 run 3 times, about 1.0B per extra pass. Qwen3.8-27B 64 layers, 3 DeltaNet then 1 gated attention |
| Standard formulas | $\text{Memory} = \text{parameters} \times \text{bytes}$, $\text{compute} = 2 \times \text{active}$, KV cache formula, attention formula, router formula, Gated DeltaNet update |
| My estimates | Shared versus expert split, distinct-experts table (section 10), bf16 and 4 bit weight sizes, sliding window and linear state examples |
| Generic or made-up numbers | The 32-layer, 8-head, 128-size cache examples and the window of 1,024 |
| Not checked | 4 bit expert training on Gemma 4 26B-A4B and Qwen3.5 MoE, KV cache of looped layers in Inkling 2 Mini |

I could not verify the three model names and their figures independently, so they rest on the model cards in the source notes.

### **9. Short notes to copy into a notebook**

Architecture Facts

1. Dense
- Every parameter works on every token. Active = total.
- Memory and compute follow total size.
- Muse Glimmer: 29.6B, about 59.2 GB at bf16, 59.2 GFLOPs per token.

2. Mixture of experts
- Router picks Top-$K$ experts per token, all experts stay in memory.
- Memory follows total, compute follows active.
- Inkling 2 Mini: 128 experts, 8 picked (6.25%), 26.4B total, about 3.4B active (12.9%).
- Shared layers always run, so 12.9% is above 6.25%.
- At large batch sizes most experts get used, so the speed advantage shrinks.
- 4 bit expert training needs tool support: Unsloth works for Inkling.

3. Looped layers
- Same layers run several times, stored layers differ from passes.
- Inkling: 24 stored layers, middle 12 run 3 times, $12 + 36 = 48$ passes.
- Active 3.4B without loops, 5.4B with them, 10.8 GFLOPs.
- Glimmer does about 5.5 times more work per token with about the same weight memory.
- Training activations grow with passes, keep batch size 1.

4. Hybrid attention
- Full attention keeps a KV cache that grows with context.
- Sliding window caps the cache at $W$. Linear attention and Gated DeltaNet keep a fixed state.
- $\text{Cache (GB)} = \frac{2 \times L \times H_{kv} \times d \times T \times b}{10^9}$, where $L$ counts full attention layers only.
- Generic example: 4.29 GB full, 1.07 GB with 1 in 4 layers full.
- Muse Glimmer 13 of 52 full, Qwen3.8-27B 16 of 64 full.

5. Rules
- $\text{Memory} \approx \text{weights} + \text{KV cache} + \text{activations and overhead}$
- Dense: all active. MoE: memory total, compute active. Looped: same weights, more passes. Hybrid: smaller full-attention cache.

Model architecture determines what gets stored, what gets computed and what must be remembered during generation. Those three decide GPU memory and inference speed.

### **10. Optional deep dive: the math**

Skip this on a first read. Each part explains a formula or table that sections 3 to 6 only describe in words.

#### **10.1 The router formula (from 4.2)**

For a token x, the router gives every expert a score g. The 8 best experts run, and their outputs are added using their scores as weights:

$$
g = \text{softmax}(x W_r), \qquad y = \sum_{i \in \text{top 8}} g_i \, E_i(x)
$$

$W_r$ is the router's weights and $E_i$ is expert $i$. Usually the 8 scores are rescaled to sum to 1. This is the standard form, not taken from the Inkling card.

#### **10.2 Estimated split between shared and expert parameters (from 4.3)**

This is my estimate. Assume all experts are the same size and every non-expert parameter is always active. Let $S$ be shared parameters and $E$ expert parameters.

$$
S + E = 26.4, \qquad S + \tfrac{8}{128}E = 3.4
$$

| Step | Calculation | Result |
|---|---|---|
| 1. Subtract the equations | $26.4 - 3.4 = (1 - 0.0625) \times E$ | $23.0 = 0.9375 \times E$ |
| 2. Expert parameters | $\frac{23.0}{0.9375}$ | about 24.5B |
| 3. Shared parameters | $26.4 - 24.5$ | about 1.9B |

$$
\boxed{\text{About 93\% of Inkling's weights are experts, about 7\% are always-active shared weights}}
$$

The always-active 1.9B alone is 7.1% of the total, which is why the active share is 12.9% and not 6.25%. Check the model card before relying on this, since embeddings may be counted differently.

#### **10.3 Why speed is not simply active parameters (from 4.4)**

The source note says speed follows active parameters. That holds for arithmetic at batch size 1. But generating is often limited by how fast weights can be read from memory, and a batch of tokens picks many different experts. If routing were random and even, the expected number of distinct experts used in a layer by $B$ tokens is:

$$
128 \times \left(1 - \left(1 - \tfrac{8}{128}\right)^{B}\right)
$$

| Batch size $B$ | Distinct experts used | Share of all 128 |
|---|---|---|
| 1 | 8 | 6.25% |
| 8 | about 52 | 40% |
| 32 | about 112 | 87% |
| 64 | about 126 | 98% |

Real routing is uneven, so true numbers are lower, but the trend holds. At large batch sizes an MoE model reads nearly all its weights on every step, so the speed advantage shrinks. It is biggest at small batch sizes.

#### **10.4 The attention formula (from 6.1)**

$$
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d}}\right)V
$$

#### **10.5 Cache scaling with context (from 6.3)**

Same generic model at longer context, with 131,072 bytes of cache per token across 32 full layers:

| Context $T$ | All 32 layers full | 1 in 4 layers full |
|---|---|---|
| 32,768 | 4.29 GB | 1.07 GB |
| 131,072 | 17.18 GB | 4.29 GB |
| 1,048,576 | 137.44 GB | 34.36 GB |

The saving is a fixed 75%. At a million tokens even the hybrid cache is 34 GB, so hybrid attention reduces the problem and does not remove it.

#### **10.6 Sliding window cache math (from 6.4)**

$$
\text{cache per layer} = 2 \times H_{kv} \times d \times \min(T, W) \times b
$$

Worked example on the same generic model: 8 global layers, 24 sliding layers, window $W = 1{,}024$ (an assumed window). Per layer per token: $2 \times 8 \times 128 \times 2 = 4{,}096$ bytes.

| Component | Calculation | At $T = 32{,}768$ | At $T = 131{,}072$ |
|---|---|---|---|
| 8 global layers | $8 \times T \times 4{,}096$ | 1.074 GB | 4.295 GB |
| 24 sliding layers | $24 \times 1{,}024 \times 4{,}096$ | 0.101 GB | 0.101 GB |
| Hybrid total | sum | 1.174 GB | 4.396 GB |
| All 32 layers full | $32 \times T \times 4{,}096$ | 4.295 GB | 17.180 GB |

$$
\boxed{\text{Counting sliding layers adds about 0.1 GB, so counting only global layers slightly undercounts}}
$$

#### **10.7 Gated DeltaNet update and state size (from 6.5)**

The Gated DeltaNet update, from the Gated Delta Networks paper and not from the model cards:

$$
S_t = \alpha_t \, S_{t-1}\left(I - \beta_t k_t k_t^{\top}\right) + \beta_t \, v_t k_t^{\top}, \qquad o_t = S_t q_t
$$

| Part | What it does |
|---|---|
| $\alpha_t$ | Fades the whole old state so stale information leaves |
| $I - \beta_t k_t k_t^{\top}$ | Erases the old value stored for key $k_t$ |
| $\beta_t v_t k_t^{\top}$ | Writes the new value for key $k_t$ |
| $o_t = S_t q_t$ | Reads the state using the query |

The state size does not depend on $T$. Illustrative numbers: 8 heads with key and value size 128 gives $8 \times 128 \times 128 = 131{,}072$ values, which is 0.26 MB per layer at bf16.

| Memory per layer at $T = 32{,}768$ | Calculation | Result |
|---|---|---|
| Full attention cache | $2 \times 8 \times 128 \times 32{,}768 \times 2\text{ bytes}$ | 134.2 MB |
| Linear attention state | $131{,}072 \times 2\text{ bytes}$ | 0.26 MB |

For these sizes the state is smaller than the cache once $T$ is above 64 tokens ($131{,}072 / 2{,}048 = 64$). The state is not free: it still uses memory and adds compute, and some implementations keep it at higher precision than bf16.