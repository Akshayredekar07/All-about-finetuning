# **01. SFT in the stack**

## **Goal**

After this note you should be able to explain, in your own words:

1. What SFT actually does to a model, and what it does not do.
2. Where SFT sits between pretraining and the later steps (DPO, RL).
3. How the SFT loss is calculated, including the two things people get wrong: label shifting and label masking.
4. When SFT is the right tool, and when prompting or RAG should come first.

## **Before you read**

- You know what a token is and what a chat template does (Stage 02).
- You have a dataset in chat format (Stage 03). If not, any `messages`-style dataset works for the examples here.

---

## **1. What SFT is, in plain words**

SFT stands for supervised fine-tuning. You take a model that already exists, show it a lot of examples of "here is a prompt, here is the answer I want", and train it so it gives answers like those.

That is all it is. There is no new kind of math. The loss is the same next-token loss the model was pretrained with. The only things that change are:

- **the data** (a few thousand carefully chosen prompt and answer pairs instead of a huge pile of raw text), and
- **which tokens count** in the loss (usually only the answer, not the prompt).

Keep this in mind. When SFT "doesn't work", the cause is almost always one of those two things: the data is bad, or the wrong tokens are being counted. It is rarely the optimizer.

---

## **2. Where SFT sits**

```mermaid
flowchart TB
    A["Pretraining: learn language and world knowledge from huge raw text"] --> B["SFT: learn the format, style and behavior you want (this stage)"]
    B --> C["Preference tuning: learn which of two answers people prefer, DPO and friends (Stage 05)"]
    C --> D["Reasoning RL: learn to solve problems by trying and getting a score, GRPO (Stage 05)"]
    D --> E["Agentic RL: learn to use tools over many turns (Stage 09)"]
    E --> F["Quantize and serve (Stage 10)"]
```

A few things worth knowing about this picture:

- **Pretraining is where the model gets its knowledge and skills.** SFT does not rebuild that. It steers it.
- **SFT comes first for a practical reason.** The later steps (DPO, RL) work much better when the model already answers in a clean, predictable format. One study that compared SFT and RL found that SFT's main job in the pipeline was to stabilize the output format so RL could then make progress (Chu et al., 2025, see sources).
- **You usually do not skip SFT.** If you jump straight to RL on a model that does not follow your format, most of your early training is wasted on format mistakes.

---

## **3. What SFT is good at**

SFT is good at teaching **how to answer**, not **what is true**.

Things SFT teaches well:

| What you want | Example |
|---|---|
| A fixed output format | Always reply with valid JSON in this shape |
| A style or tone | Short, friendly, no jargon |
| A behavior pattern | Ask a follow-up question when the request is vague |
| Tool-call shape | Emit a function call with the right argument names |
| Domain habits | Answer billing questions in the way your support team writes them |
| Knowing when to stop | End the reply cleanly instead of rambling |

### **The evidence: LIMA**

The best-known result here is LIMA (Zhou et al., 2023). The team fine-tuned a 65B LLaMA model on only **1,000** carefully chosen prompt and answer pairs (about 750,000 tokens in total), with plain SFT and no RL and no preference training. In their human comparison, LIMA's answers were equal to or better than GPT-4's in 43% of cases, and the number was 58% against Bard and 65% against DaVinci003, which had been trained with human feedback.

Their explanation is called the **Superficial Alignment Hypothesis**: almost all of a model's knowledge and ability comes from pretraining, and the later "alignment" step mostly teaches which style of answer to use when talking to users.

Be careful how you use this:

- It was tested on a 65B model with very carefully selected data. It does **not** prove that 1,000 examples are enough for your task or your model.
- A later study (LIMIT, Jha et al., 2023) did reproduce the "small, good dataset beats a big, messy one" pattern on other models, which is a good sign, but it is still one kind of task: general instruction following.
- What you can safely take from it: **quality and variety of examples matter more than raw count.** That matches rule 1 in Stage 03 ("diversity over volume").

---

## **4. What SFT is bad at**

### **4.1 Adding new facts**

It is tempting to think "I will fine-tune the model on my company documents and it will know them". Mostly, it will not, and it can make things worse.

A study from Google and Technion (Gekhman et al., EMNLP 2024) tested this on closed-book question answering. They split fine-tuning examples into ones the model already knew the answer to and ones it did not. What they found:

- Examples with **new** facts were learned much more slowly than examples the model already knew.
- Once the model did learn those new examples, its tendency to give wrong answers on things it *did* know went up, in a roughly straight-line way.
- Stopping training early reduced the damage, and so did removing the examples with unknown facts. Removing them lowered the risk of overfitting without hurting results.
- Their conclusion: fine-tuning mostly teaches the model to *use* knowledge it already has more effectively, not to absorb new knowledge.

Note the limit: this was closed-book QA. But it matches what practitioners see everywhere, and it is why the roadmap says: **fine-tuning changes behavior, format and style. It is a poor way to add facts.** If the model needs facts that live in your documents, use RAG.

### **4.2 Preferences and reasoning**

The roadmap's short version:

- SFT teaches format, style and behavior.
- Preferences ("answer A is better than answer B") are taught with DPO and similar methods (Stage 05).
- Reasoning gains come from RL against a checkable reward (Stage 05).

Treat this as a good working rule, not a law of nature. The research is still moving. The "SFT memorizes, RL generalizes" paper (Chu et al., ICML 2025) found that on their card-game and navigation tasks, RL carried over better to changed rules than SFT did. But later work argues the picture depends a lot on the SFT data itself: one study (arXiv 2510.00237) reports that adding variety to the prompts helped SFT handle unseen instruction wording, and another (arXiv 2611.14912) is titled "Rethinking 'RL Generalizes, SFT Memorizes': The Role of SFT Data". So the honest takeaway is: **do not assume SFT cannot generalize, and do not assume it will. Test on held-out variations of your task.**

---

## **5. The method gate (do this before any SFT)**

From the roadmap, in order:

1. **Prompting.** If the base model can do the task with a few examples in the prompt, you are done. Stop here.
2. **RAG.** If the problem is missing facts that live in documents, retrieve them. Stop here.
3. **SFT.** If the problem is stable format, style or behavior, and prompting keeps getting it wrong, fine-tune.

| Choose | When | Skip it when |
|---|---|---|
| Prompting | The model can already do it with examples in the prompt | Output format or behavior is wrong again and again |
| RAG | The model lacks facts that live in documents | The problem is style, format or tool behavior |
| SFT / PEFT | You need a stable format, style or domain behavior | Your data is small, noisy or contaminated |
| Preference tuning / RL | SFT works but preferences or reasoning need to improve | You have no SFT base or no reliable reward |

A simple test: **if you can fix it by rewriting the prompt, you do not need SFT.**

---

## **6. How the SFT loss works**

This is the part to understand properly. Everything in the later notes (LoRA, QLoRA, TRL flags) sits on top of it.

### **6.1 The core idea**

At every position in the text, the model guesses the next token. If it gave the right token a high probability, the loss at that position is small. If it gave it a low probability, the loss is big. Average these over the positions you care about.

$$
\mathcal{L} = -\frac{1}{N}\sum_{t \in \text{kept}} \ln p_\theta\left(y_t \mid y_{<t}\right)
$$

Read it as: for each kept token $y_t$, take the probability the model gave it (knowing all earlier tokens), take the negative log, then average over the $N$ kept tokens.

Why the negative log? Because it is $0$ when the probability is $1$ (perfect), and it grows as the probability shrinks:

$$-\ln(1.0) = 0$$

$$-\ln(0.5) = 0.6931$$

$$-\ln(0.1) = 2.3026$$

**Symbols**

| Symbol | Meaning |
|---|---|
| $y_t$ | the correct token at position $t$ |
| $y_{<t}$ | all tokens before position $t$ (what the model has seen) |
| $p_\theta(y_t \mid y_{<t})$ | the probability the model (weights $\theta$) gives to the correct token |
| $z$ | the raw scores ("logits") the model outputs, one per vocabulary token |
| $p_i$ | softmax of the scores: $p_i = e^{z_i} / \sum_j e^{z_j}$ |
| $\ell_t$ | loss at one position: $\ell_t = -\ln p_{y_t}$ |
| $N$ | number of kept (not masked) positions |
| $z^{[L]}$, $a^{[L]}$ | scores and probabilities of the output layer (the notation used from 6.10 on) |

So the model never outputs probabilities directly. It outputs scores $z$, softmax turns them into probabilities, and the loss is the negative log of the correct token's probability. Section 6.10 walks through one position with real numbers.

**Key points**

- SFT loss is next-token loss, averaged over kept tokens only.
- Loss at one position is $-\ln p$ of the correct token: 0 if perfect, large if the model was surprised.

### **6.2 What the model actually sees**

Say your training example is this chat:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
Paris.<|im_end|>
```

The chat template turns your `messages` list into this text, and the tokenizer turns the text into token ids. The model then reads the whole thing, left to right.

For SFT you usually want the loss to count only here:

```
Paris.<|im_end|>
```

The system message and the user question are context. You are not trying to teach the model to write questions. (The exact tokens at the boundary, such as the newline after the assistant header, differ by model. We will print the real ones in Lab 04 instead of guessing.)

### **6.3 Step one: shifting**

The model reads token 1 and predicts token 2. It reads tokens 1 and 2 and predicts token 3. And so on. So the answer for position $t$ is the token at position $t+1$.

In Hugging Face causal language models you do **not** shift the labels yourself. The docs say the labels are shifted inside the model, so you can pass `labels = input_ids`. Internally it drops the last prediction (nothing comes after it) and the first label (nothing predicts it):

| | pos 1 | pos 2 | pos 3 | pos 4 | pos 5 | pos 6 |
|---|---|---|---|---|---|---|
| `input_ids` | 1 | 2 | 3 | 4 | 5 | 6 |
| `labels` (what you pass in) | 1 | 2 | 3 | 4 | 5 | 6 |
| targets (what the loss compares against) | 2 | 3 | 4 | 5 | 6 | ignored (nothing follows) |

People get this wrong when they build labels by hand and shift them one more time. That gives a model that is trained to predict the token two steps ahead, and the loss looks strange.

### **6.4 Step two: masking with -100**

You choose which positions count by setting their label to `-100`. That is the "ignore" value. Any position with `-100` adds nothing to the loss and sends no gradient back.

Padding tokens are also set to `-100`, so empty space at the end of a short example does not count.

**Key points**

- You pass `labels = input_ids`. The model shifts by one inside.
- `-100` means "skip this position": no loss, no gradient.
- Prompt and padding tokens get `-100`.

### **6.5 A worked example with real numbers**

A tiny sequence of 6 tokens: three prompt tokens (`Q1 Q2 Q3`) and three answer tokens (`A1 A2 END`). `END` is the end-of-turn token.

Suppose the model gives the correct next token these probabilities:

| Position (what it reads) | Correct next token | Probability model gave | Loss = −ln(p) |
|---|---|---|---|
| Q1 | Q2 | 0.10 | 2.3026 |
| Q2 | Q3 | 0.20 | 1.6094 |
| Q3 | A1 | 0.50 | 0.6931 |
| A1 | A2 | 0.25 | 1.3863 |
| A2 | END | 0.80 | 0.2231 |
| END | (nothing) | | not counted |

The five losses, one line each:

$$-\ln(0.10) = 2.3026$$

$$-\ln(0.20) = 1.6094$$

$$-\ln(0.50) = 0.6931$$

$$-\ln(0.25) = 1.3863$$

$$-\ln(0.80) = 0.2231$$

**Option A: count everything** (5 predictions):

$$
\mathcal{L}_A = \frac{2.3026 + 1.6094 + 0.6931 + 1.3863 + 0.2231}{5}
$$

$$
\mathcal{L}_A = \frac{6.2145}{5}
$$

$$
\mathcal{L}_A = \boxed{1.2429}
$$

**Option B: count only the answer** (the last 3 predictions, the first two are set to `-100`):

$$
\mathcal{L}_B = \frac{0.6931 + 1.3863 + 0.2231}{3}
$$

$$
\mathcal{L}_B = \frac{2.3025}{3}
$$

$$
\mathcal{L}_B = \boxed{0.7675}
$$

Two things to notice:

1. **The numbers are different.** Same model, same text, different loss. So you can never compare loss values between runs that mask differently. When you compare runs, check the masking first.
2. **The prompt tokens carry the biggest losses here** (2.30 and 1.61). In Option A the model would spend effort learning to predict the prompt. In Option B it ignores them completely and learns only the answer.

A small extra: the three answer losses add up to 2.3026, which is exactly:

$$-\ln(0.5 \times 0.25 \times 0.8) = -\ln(0.1) = 2.3026$$

The loss is just the negative log of "how likely the model thought the whole answer was", split across tokens. The perplexity of Option B, step by step:

$$
e^{\mathcal{L}_B} = e^{0.7675}
$$

$$
e^{0.7675} \approx \boxed{2.15}
$$

Roughly: "the model was choosing between about two tokens at each answer step".

**Key points**

- Same predictions give 1.2429 (count all) or 0.7675 (answer only).
- Compare runs only if they mask the same tokens.
- Perplexity is $e^{\text{loss}}$: about how many tokens the model was torn between.

### **6.6 Which tokens should count?**

| Style | What counts | TRL setting | Use when |
|---|---|---|---|
| Whole text | Prompt and answer | `completion_only_loss=False` (or plain `text` data) | Continued pretraining on raw text |
| Completion only | Only the completion part | A prompt-completion dataset. `completion_only_loss` is on by default for these | You have clean prompt and completion pairs |
| Assistant only | Only assistant turns in a chat | `assistant_only_loss=True` on a chat (`messages`) dataset | Multi-turn chats. System and user turns are context |

Facts about the TRL settings (from the current docs):

- `assistant_only_loss=True` only works with chat-format data, and the chat template must mark where assistant text starts and ends using `{% generation %}` and `{% endgeneration %}`. For some known families, such as Qwen3, TRL patches the template for you. For other models, check yourself.
- The two options can be combined: use a conversational prompt-completion dataset with `assistant_only_loss=True`.
- The old `DataCollatorForCompletionOnlyLM` appears only in older docs. Do not use it. The flags above replace it.

### **6.7 The end token matters**

Look at the example again: the answer ends with `<|im_end|>`. If that token is masked out, the model never learns to produce it, and at inference time it will keep talking after the answer is done.

So when you check masking (Lab 04), always confirm that the end-of-turn token is **counted**, and that the prompt is **not**.

### **6.8 How the average is taken**

The loss is averaged over the tokens that are kept (TRL describes its logged loss as the average over non-masked tokens). So inside a batch, a long answer contributes more tokens, and therefore more total weight, than a short one. If your dataset mixes one-word answers with long essays, the essays dominate the gradient. That is not wrong, but you should know it is happening. (Section 6.12 shows how gradient accumulation can change this with real numbers, and note 08 goes deeper.)

### **6.9 Lower loss does not mean a better model**

- Training loss can go down because the model is memorizing your examples.
- Eval loss on held-out examples is a better signal. If training loss keeps falling and eval loss starts rising, stop.
- Neither number tells you whether the answers are good. Always read real outputs from a held-out set, next to the base model's outputs on the same prompts.

This follows the repo rule: **measure, do not claim.** A loss curve alone is not a result.

### **6.10 Hands-on: one position, from scores to a weight update**

This is the same forward, loss, backward, update loop as in a normal network, shrunk to one position so you can follow every number. The output layer is layer 1 of a one-layer network, so we use bracket notation: $a^{[0]}$ is the input, $W^{[1]}$ the weights, $z^{[1]}$ the scores, $a^{[1]}$ the probabilities, $\delta^{[1]}$ the error signal.

```mermaid
flowchart LR
    a0["a[0] = [1, 2] (last hidden vector)"] --> z1["z[1] = W[1] a[0] (4 scores)"]
    z1 --> a1["a[1] = softmax(z[1]) (4 probabilities)"]
    a1 --> L["loss = -ln of the correct token's probability"]
```

**Setup**

- Vocabulary of 4 tokens.
- The correct next token is token 2.
- Learning rate $\eta = 0.5$ (large on purpose so the change is easy to see; real SFT uses much smaller steps).

$$a^{[0]} = \begin{bmatrix} 1 \\ 2 \end{bmatrix} \qquad W^{[1]} = \begin{bmatrix} 1 & 0.5 \\ 0 & 0.5 \\ 0.1 & 0 \\ -0.5 & -0.25 \end{bmatrix}$$

**Step 1. Scores $z^{[1]} = W^{[1]} a^{[0]}$, row by row**

$$z^{[1]}_1 = 1 \cdot 1 + 0.5 \cdot 2 = 1 + 1 = 2.0$$

$$z^{[1]}_2 = 0 \cdot 1 + 0.5 \cdot 2 = 0 + 1 = 1.0$$

$$z^{[1]}_3 = 0.1 \cdot 1 + 0 \cdot 2 = 0.1 + 0 = 0.1$$

$$z^{[1]}_4 = -0.5 \cdot 1 + (-0.25) \cdot 2 = -0.5 - 0.5 = -1.0$$

**Step 2. Softmax, $a^{[1]}_i = e^{z_i} / \sum_j e^{z_j}$**

$$e^{2.0} = 7.3891 \qquad e^{1.0} = 2.7183 \qquad e^{0.1} = 1.1052 \qquad e^{-1.0} = 0.3679$$

$$\sum_j e^{z_j} = 7.3891 + 2.7183 + 1.1052 + 0.3679 = 11.5804$$

$$a^{[1]}_1 = 7.3891 / 11.5804 = 0.6381$$

$$a^{[1]}_2 = 2.7183 / 11.5804 = 0.2347$$

$$a^{[1]}_3 = 1.1052 / 11.5804 = 0.0954$$

$$a^{[1]}_4 = 0.3679 / 11.5804 = 0.0318$$

**Step 3. Loss.** The correct token is token 2:

$$\ell = -\ln(0.2347) = \boxed{1.4493}$$

The model gave the right token only 23.5%. Token 1 had 63.8%.

**Step 4. Error signal $\delta^{[1]} = a^{[1]} - \text{onehot}$**

$$\delta^{[1]}_1 = 0.6381 - 0 = 0.6381$$

$$\delta^{[1]}_2 = 0.2347 - 1 = -0.7653$$

$$\delta^{[1]}_3 = 0.0954 - 0 = 0.0954$$

$$\delta^{[1]}_4 = 0.0318 - 0 = 0.0318$$

Positive means "push this score down", negative means "push this score up". Only the correct token gets pushed up.

**Step 5. Weight gradient $\partial \ell / \partial W^{[1]} = \delta^{[1]} (a^{[0]})^\top$, row by row**

$$\text{row 1} = 0.6381 \cdot [1, 2] = [0.6381,\ 1.2761]$$

$$\text{row 2} = -0.7653 \cdot [1, 2] = [-0.7653,\ -1.5305]$$

$$\text{row 3} = 0.0954 \cdot [1, 2] = [0.0954,\ 0.1909]$$

$$\text{row 4} = 0.0318 \cdot [1, 2] = [0.0318,\ 0.0635]$$

**Step 6. Update, $W^{[1]}_{\text{new}} = W^{[1]} - \eta\, \partial \ell / \partial W^{[1]}$ with $\eta = 0.5$**

$$\text{row 1} = [1, 0.5] - 0.5 \cdot [0.6381, 1.2761] = [0.6810,\ -0.1381]$$

$$\text{row 2} = [0, 0.5] - 0.5 \cdot [-0.7653, -1.5305] = [0.3826,\ 1.2653]$$

$$\text{row 3} = [0.1, 0] - 0.5 \cdot [0.0954, 0.1909] = [0.0523,\ -0.0954]$$

$$\text{row 4} = [-0.5, -0.25] - 0.5 \cdot [0.0318, 0.0635] = [-0.5159,\ -0.2818]$$

**Step 7. Run forward again with the new weights**

$$z^{[1]}_{\text{new}} = [0.4048,\ 2.9132,\ -0.1386,\ -1.0794]$$

$$a^{[1]}_{\text{new}} = [0.0710,\ 0.8717,\ 0.0412,\ 0.0161]$$

$$\ell_{\text{new}} = -\ln(0.8717) = \boxed{0.1373}$$

The correct token went from 23.5% to 87.2%, and the loss fell from 1.4493 to 0.1373 in one step. (With a real learning rate it would take many steps, and one example never fully decides anything.)

**If this position were masked**, its loss term is multiplied by 0, so every number in steps 4 to 6 becomes zero and $W^{[1]}$ does not change because of it. That is all `-100` does.

Status: all numbers computed in the sandbox with a plain numeric script on 2026-12-17 (checked). A torch version is snippet 7.3 (not run yet).

**Key points**

- Scores, then softmax, then $-\ln$ of the correct token's probability.
- The error signal is $\delta^{[1]} = a^{[1]} - \text{onehot}$: push the correct token up, the others down.
- Gradient on $W^{[1]}$ is that error times the input $a^{[0]}$, exactly as in a normal layer.
- A masked position contributes zero loss and zero gradient.

### **6.11 Hands-on: what the mask does to each token's weight**

Go back to the 6-token example in 6.5. Every kept token's loss is divided by $N$, so each kept token pulls on the weights with strength $1/N$.

**Option A: count everything, $N = 5$**

$$\text{weight of each kept token} = 1/5 = 0.20$$

$$\text{prompt tokens (2 of them)} = 2 \cdot 0.20 = 0.40 \quad (40\% \text{ of the gradient})$$

$$\text{answer tokens (3 of them)} = 3 \cdot 0.20 = 0.60$$

**Option B: answer only, $N = 3$**

$$\text{weight of each kept token} = 1/3 = 0.333$$

$$\text{answer tokens (3 of them)} = 3 \cdot 0.333 = 1.00 \quad (100\% \text{ of the gradient})$$

**How much harder does each answer token pull?**

$$\frac{0.333}{0.20} = \boxed{1.67} = \frac{5}{3}$$

General rule, with a mask $m_t$ that is 1 for kept positions and 0 for masked ones:

$$\mathcal{L} = \frac{\sum_t m_t\, \ell_t}{\sum_t m_t} \qquad \delta^{[L]}_t = \frac{m_t}{\sum_s m_s}\,\left(a^{[L]}_t - \text{onehot}_t\right)$$

**Key points**

- Masking does not just remove prompt tokens. It also raises the weight of the answer tokens.
- Every kept token gets weight $1/N$.

### **6.12 Hands-on: gradient accumulation and the token average**

Gradient accumulation means you run several small batches (micro-batches), add up the gradients, and then update once. It is how you get a large effective batch on a small GPU. The catch: the average has to be taken over the right set of tokens.

Take two micro-batches that you accumulate before one update:

| | Kept tokens | Sum of token losses | Mean loss |
|---|---|---|---|
| Micro-batch 1 | 2 | 3.0 | 1.5 |
| Micro-batch 2 | 8 | 4.0 | 0.5 |

**What the loss should be (average over all 10 kept tokens):**

$$\mathcal{L}_{\text{token}} = \frac{3.0 + 4.0}{2 + 8}$$

$$= \frac{7.0}{10}$$

$$= \boxed{0.70}$$

**What you get if each micro-batch is averaged first, then the two means are averaged:**

$$\mathcal{L}_{\text{mean of means}} = \frac{1.5 + 0.5}{2}$$

$$= \frac{2.0}{2}$$

$$= \boxed{1.00}$$

They differ (0.70 against 1.00). The weight of each token also differs.

**Mean-of-means way**

$$\text{token in micro-batch 1:}\quad \frac{1}{2} \cdot \frac{1}{2} = 0.25$$

$$\text{token in micro-batch 2:}\quad \frac{1}{2} \cdot \frac{1}{8} = 0.0625$$

$$\frac{0.25}{0.0625} = \boxed{4}$$

A token in the short micro-batch pulls 4 times harder than a token in the long one.

**Token-average way**

$$\text{every kept token:}\quad \frac{1}{10} = 0.10$$

Why this matters: whether your trainer does it one way or the other changes the loss value you see and which examples dominate. When it matters (very uneven lengths), check how your TRL and transformers versions normalize across accumulation steps. Do not assume. Note 08 does this check properly. The status for the exact TRL behavior is **not verified here**.

**Key points**

- The right average is total loss over total kept tokens.
- Averaging per micro-batch first gives short micro-batches too much weight.
- Check your trainer version's behavior before trusting loss values across different accumulation settings.

### **6.13 Quick reference: all formulas in this note**

| Step | Formula |
|---|---|
| Scores to probabilities | $a^{[L]}_i = e^{z^{[L]}_i} / \sum_j e^{z^{[L]}_j}$ |
| Loss at one position | $\ell_t = -\ln p_{y_t}$ |
| SFT loss | $\mathcal{L} = \sum_t m_t \ell_t / \sum_t m_t$ |
| Error signal at the output | $\delta^{[L]} = a^{[L]} - \text{onehot}(y)$ |
| Gradient on output weights | $\partial \ell / \partial W^{[L]} = \delta^{[L]} (a^{[L-1]})^\top$ |
| Update | $W^{[L]} \leftarrow W^{[L]} - \eta\, \partial \mathcal{L} / \partial W^{[L]}$ |
| Perplexity | $e^{\mathcal{L}}$ |
| Weight of each kept token | $1 / N$ |

---

## **7. Implementation (code)**

### **7.1 Reproduce section 6 with plain PyTorch**

This needs only `torch`. It builds the same shape as the worked example (3 prompt tokens, 3 answer tokens), applies the shift and the mask, and checks the library loss against a hand-written one.

```python
# ── 1. Imports and setup ──
    # torch only, no numpy
import torch
import torch.nn.functional as F

torch.manual_seed(0)
vocab = 10


# ── 2. Labels: mask the prompt ──
    # 3 prompt tokens, then 3 answer tokens (the last one plays the role of END)
input_ids = torch.tensor([[3, 7, 1, 4, 2, 9]])
labels = input_ids.clone()
labels[:, :3] = -100


# ── 3. Shift ──
    # the row at position t predicts the token at position t+1
logits = torch.randn(1, 6, vocab)
shift_logits = logits[:, :-1, :]
shift_labels = labels[:, 1:]


# ── 4. Library loss ──
    # cross_entropy ignores -100 by default
lib = F.cross_entropy(
    shift_logits.reshape(-1, vocab),
    shift_labels.reshape(-1),
    ignore_index=-100,
)


# ── 5. Manual loss ──
    # log-prob of the correct token, averaged over kept positions
logp = F.log_softmax(shift_logits, dim=-1)
keep = shift_labels != -100
picked = logp.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
manual = -(picked[keep]).mean()


# ── 6. Compare ──
    # kept tokens should be 3, and the two losses should match
print("kept tokens:", keep.sum().item())
print("library loss:", lib.item())
print("manual loss:", manual.item())
print("losses match:", "✓" if torch.allclose(lib, manual) else "✕")
assert torch.allclose(lib, manual)
```

What to check when you run it: `kept tokens:` is 3, and the two losses match. Then change `labels[:, :3] = -100` to `labels[:, :1] = -100` and watch the kept count and the loss change.

*Status: the logic was checked by hand and the worked-example numbers were computed with Python's `math`. This snippet itself has not been executed yet because my sandbox has no PyTorch. Run it once in Lab 01 and fix this line if anything differs.*

### **7.2 Build the mask for a real chat (teaching sketch)**

TRL does this for you, so this is only to see what happens. The idea: find where the prompt ends, and set everything before it to `-100`.

```python
# ── 1. Tokenizer and chat ──
    # same model as the QLoRA lab
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")

messages = [
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "Paris."},
]


# ── 2. Token ids ──
    # return_dict=False gives a plain list (transformers v5 returns a dict by default)
prompt_ids = tok.apply_chat_template(
    messages[:-1], add_generation_prompt=True, tokenize=True, return_dict=False
)
full_ids = tok.apply_chat_template(messages, tokenize=True, return_dict=False)


# ── 3. Mask everything up to the start of the answer ──
    # the prompt part is ignored, the answer and end token are counted
labels = list(full_ids)
labels[: len(prompt_ids)] = [-100] * len(prompt_ids)


# ── 4. Print ──
    # each token and whether it counts
for tid, lab in zip(full_ids, labels):
    print(f"{tok.decode([tid])!r:20} {'ignored' if lab == -100 else 'COUNTED'}")
```

What to look for in the output: the user question is `ignored`, and the answer plus the end-of-turn token are `COUNTED`.

*Status: not run yet. Fixed on 2026-12-17: in transformers v5 `apply_chat_template` returns a dict (`return_dict=True` is the default), so the first version of this snippet would have measured the number of dict keys instead of the number of tokens. I checked this in the v5 migration guide and docs. Some chat templates also add extra tokens (for example empty thinking blocks) that make the "prompt ends here" boundary move. If the printout looks off, that is exactly the kind of template problem Lab 04 is meant to catch, so write down what you see.*

### **7.3 Reproduce section 6.10 (one position, one update)**

```python
# ── 1. Setup ──
    # same numbers as section 6.10
import torch
import torch.nn.functional as F

W = torch.tensor([[1.0, 0.5], [0.0, 0.5], [0.1, 0.0], [-0.5, -0.25]], requires_grad=True)
a0 = torch.tensor([1.0, 2.0])
target = torch.tensor([1])


# ── 2. Forward, loss, backward ──
    # expect probabilities near [0.6381, 0.2347, 0.0954, 0.0318] and loss near 1.4493
z1 = W @ a0
loss = F.cross_entropy(z1.unsqueeze(0), target)
loss.backward()

print("probs:", torch.softmax(z1, dim=0).detach())
print("loss:", loss.item())
print("grad W:", W.grad)


# ── 3. Update and forward again ──
    # expect loss after the update near 0.1373
with torch.no_grad():
    W -= 0.5 * W.grad

new_loss = F.cross_entropy((W @ a0).unsqueeze(0), target)
print("loss after update:", new_loss.item())
```

*Status: not run yet, run it in Lab 01. The expected values in the comments come from the sandbox calculation in 6.10.*

---

## **8. What goes wrong (and what it looks like)**

| Symptom | Likely cause | How to check |
|---|---|---|
| Model keeps talking after the answer | The end-of-turn token was masked or missing | Print the labels for one example, confirm the end token is counted |
| Loss looks too high or too low compared with another run | The runs mask differently | Compare kept-token counts, not just loss values |
| Model repeats the user's question or writes fake user turns | Loss was counted on prompt tokens | Check masking; use `assistant_only_loss` or prompt-completion format |
| Model sounds right but is wrong on your facts | You tried to teach facts with SFT | Use RAG; read section 4.1 |
| Training loss falls, outputs get worse | Overfitting or noisy data | Watch eval loss, read held-out outputs |
| `assistant_only_loss=True` gives an error or all labels are `-100` | The chat template has no `{% generation %}` markers | Use a model TRL patches, or add the markers yourself |
| Weird loss, model learns the wrong thing | Labels were shifted twice | Pass `labels = input_ids` (or masked copy) and let the model shift |
| Examples silently cut off | `max_length` is too small (TRL default is 1024; longer examples are cut from the right) | Check token lengths against `max_length`; the end token may be cut off too |
| Loss value changes when you only change accumulation steps | Normalization across micro-batches differs (section 6.12) | Compare token-averaged loss, check the trainer's behavior |

The `max_length` row is easy to miss. If an example is longer than `max_length`, the end of the answer, including the end token, is the part that gets cut.

---

## **9. Should I SFT? A quick checklist**

Answer these before starting any run.

1. Did I try a better prompt, with a few examples inside it? Did it fail in a way I can describe?
2. Is the problem about format, style or behavior (and not missing facts)?
3. Do I have at least a few hundred to a few thousand clean, varied examples, and have I read 100 of them by hand?
4. Is my eval set held out, and decontaminated from the training data?
5. Do I know my baseline (the base model's score on the same eval set) so I can show a real difference?
6. Do I know which tokens will be counted in the loss, and have I looked at one real example?

If you cannot say yes to 4 and 5, do not start. You will have nothing to measure.

---

## **10. What we do in the labs**

- **Lab 04** (QLoRA SFT run): decode one tokenized batch, print which positions are `-100`, confirm the end token is counted, then train. We also record the base model's eval loss and sample answers on the same held-out set as the stated baseline.
- **Lab 01** (LoRA from scratch): first place to run snippets 7.1 and 7.3 and confirm they match the numbers in this note.

---

## **11. Check yourself**

Try to answer without looking back.

1. SFT uses the same loss as pretraining. What two things are different?
2. Why does the label list contain `-100`, and what happens at those positions?
3. Do you shift labels yourself in Hugging Face? Why or why not?
4. Two runs show loss 0.77 and 1.24 on the same model and text. What is the first thing you check?
5. Why can masking out the end-of-turn token make a model ramble?
6. Your company wants the model to know last quarter's pricing. SFT, RAG or prompting, and why?

**Short answers:**

1. The data (curated prompt and answer pairs) and which tokens count (usually only the answer).
2. `-100` means "ignore". Those positions add nothing to the loss and give no gradient. Used for prompts and padding.
3. No. The model shifts internally, so you pass `labels = input_ids` (with masked positions set to `-100`).
4. Whether they mask the same tokens. The worked example in 6.5 gives 1.24 or 0.77 from the same predictions.
5. The model never gets a training signal to produce that token, so it does not learn to stop.
6. RAG. Pricing is a fact that changes, and fine-tuning is a poor and risky way to add facts (section 4.1).

---

## **12. Interview questions on this topic (top 10)**

**How this list was built.** I did not find one trusted ranking of "the most asked SFT questions", so I do not call this a survey. I read several interview prep sources and kept the questions that show up again and again: an LLM textbook-style interview guide (LLMBase), a practitioner post on LeetCode, a fine-tuning interview list, a GitHub list of 100+ LLM interview questions, and a write-up from someone who failed the "RAG vs fine-tuning" question in a mock interview. The answers below are written by me, in plain words, and match what this note teaches. They are not copied from those sources.

**How to use it.** Say each answer out loud in 30 to 45 seconds. Do not memorize the exact words. Remember the three or four points and the one number or example. One tip from the prep write-ups: interviewers are mostly testing your judgment, not your definitions. So always say *when* you would use something, not only *what* it is.

### **Q1. What is SFT, and how is it different from pretraining?**

"SFT means taking a pretrained model and training it further on prompt and answer pairs, so it answers in the format and style I want. The loss is the same next-token loss as in pretraining. What changes is the data, which is small and chosen carefully, and the masking, because I usually count only the answer tokens. Pretraining is where the model gets its knowledge. SFT steers how it uses that knowledge."

**If they push:** *Is it a different algorithm?* No. Same loss, different data and different mask.

### **Q2. When would you fine-tune instead of using RAG or prompting?**

"I go in order. First prompting, because if a better prompt with a few examples works, I am done. Then RAG, if the problem is missing or changing facts, like pricing or policies. I fine-tune when the problem is behavior, like a fixed output format, a tone, or the shape of a tool call, and prompting keeps getting it wrong. They also work together: fine-tune for style, RAG for facts."

**If they push:** *How do you know it was worth it?* I compare the tuned model against the base model with a good prompt, on a held-out set. If the gap is not clear, I should not have fine-tuned.

### **Q3. Why do we mask the prompt tokens, and which tokens get gradients?**

"I want the model to learn what the assistant should say, not to predict the user's text. So I set the labels for prompt and padding tokens to minus 100, and they add nothing to the loss. In a multi-turn chat, all earlier turns are context and only the assistant turns are counted. A small example: the same predictions gave a loss of 1.24 when I counted everything, and 0.77 when I counted only the answer. So I always check the mask before comparing two runs."

**If they push:** *Do the prompt tokens get any gradient at all?* They have no loss term of their own. But the answer tokens look back at the prompt, so the layers that built the prompt's representations still get updated. Nothing is frozen.

### **Q4. Can you teach a model new facts with SFT?**

"Not reliably. A study by Gekhman and others found that examples with facts the model did not already know were learned slowly. Once the model did learn them, it gave more wrong answers on things it used to know. So SFT mostly teaches the model to use knowledge it already has. If the facts change, or live in documents, I use RAG."

**If they push:** *How would you reduce the risk?* Stop training early, and remove examples that contain facts the model clearly does not know. That study found both helped.

### **Q5. Is more SFT data always better?**

"No. The LIMA paper fine-tuned a 65B model on only 1,000 carefully chosen examples, and humans often rated it as good as or better than much more heavily trained models. Their idea is that the model learns its knowledge in pretraining, and SFT mostly teaches style and format. But that was one kind of task on a strong base model, so I would not say 1,000 is always enough. I would say quality and variety beat raw count, and then I would test it."

**If they push:** *So how much would you start with?* A few hundred to a few thousand clean, varied examples. I read at least 100 by hand first, then check whether adding more actually helps on the held-out set.

### **Q6. What is catastrophic forgetting, and how do you reduce it?**

"After training on a narrow dataset, the model can get worse at things it used to do well, like general chat, code or math, because its weights moved toward the new data. To reduce it, I use LoRA so fewer weights change, I keep the learning rate and number of epochs low, I mix in some general data, which is called replay, and I check a small regression set before and after."

**If they push:** *How do you know it happened?* I run the same small general benchmark on the base model and the tuned model. If the score drops by more than the noise, it happened. We do this properly in note 10 and Lab 07.

### **Q7. Why must the chat template match between training and serving?**

"The model learns what comes after specific role markers and end tokens. If production uses a different template, the model sees a prefix it never trained on, so quality drops, or it fails to stop. I train and serve with the same tokenizer and `apply_chat_template`, and I print one real example before I start training."

**If they push:** *What else goes wrong with templates?* The `assistant_only_loss` flag needs generation markers in the template. Without them you can get an error or a mask that hides everything. TRL patches some families, such as Qwen3, but I check instead of trusting it.

### **Q8. Training loss keeps going down, but the outputs look worse. What do you check?**

"First, eval loss on held-out data. If training loss falls while eval loss rises, it is overfitting, so fewer epochs or more varied data. Then I read real outputs next to the base model's outputs on the same prompts, because loss does not measure quality. I also check the mask and template for mistakes, and whether examples were cut off by `max_length`, because the end of the answer is the part that gets cut."

**If they push:** *Which metrics?* Accuracy on held-out prompts, format checks such as valid JSON, and a regression check on general tasks.

### **Q9. Why do SFT before DPO or RL?**

"Preference training and RL work best when the model already answers in a clean, predictable format. One study that compared SFT and RL found that SFT's main job was to stabilize the output format, so RL could then make progress. SFT also gives a starting point close to the behavior I want. Without it, early training is wasted on fixing format mistakes."

**If they push:** *Does SFT hurt generalization?* It can, but it is not settled. Chu and others found RL carried over better to changed rules in their tasks, while later work says the variety in the SFT data matters a lot. So I test on held-out variations of my task instead of assuming.

### **Q10. Your fine-tuned model keeps talking after it has answered. What happened?**

"Most likely it never learned to produce the end-of-turn token. Either that token was masked out of the loss, left out of the data, or cut off because the example was longer than `max_length`. I print the labels for one example and confirm the end token is counted, then compare token lengths against `max_length`, and make sure the stop token used at inference matches the one in the template."

**If they push:** *How would you catch this earlier?* Decode one tokenized batch before training and look at which tokens are counted. That takes two minutes and is Step 1 of Lab 04.

---

## **Sources**

- LIMA: Less Is More for Alignment (Zhou et al., 2023). https://arxiv.org/abs/2305.11206
- LIMIT: Less Is More for Instruction Tuning Across Evaluation Paradigms (Jha et al., 2023). https://arxiv.org/abs/2311.13133
- Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations? (Gekhman et al., EMNLP 2024). https://arxiv.org/abs/2405.05904
- SFT Memorizes, RL Generalizes (Chu et al., ICML 2025). https://arxiv.org/abs/2501.17161
- Later work on SFT data and generalization: https://arxiv.org/abs/2510.00237 and https://arxiv.org/abs/2611.14912
- Hugging Face Transformers docs: label shifting and `-100` in causal LM loss (perplexity guide). https://huggingface.co/docs/transformers/main/perplexity
- Transformers v5 migration guide (`apply_chat_template` now returns a dict). https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md
- TRL SFT Trainer docs: completion-only and assistant-only loss, packing, `max_length`. https://huggingface.co/docs/trl/sft_trainer
- Roadmap: `roadmap-nov2026/complete-readmap.md`, Stage 04 and the method gate.
- Interview question sources (read for which questions repeat, answers rewritten in my own words):
  - LLMBase, "Instruction Tuning and SFT", interview guide. https://spawn08.github.io/llmbase/03_training/instruction_tuning/
  - LLM Interview Questions I have Been Preparing Recently (LeetCode discuss, Sep 2026). https://leetcode.com/discuss/post/8539717/llm-interview-questions-i-have-been-prep-qv0z/
  - SimranAnand1/LLMInterviewQuestions (GitHub). https://github.com/SimranAnand1/LLMInterviewQuestions
  - Fine-tuning interview questions (dev-atlas). https://atypicalesper.github.io/dev-atlas/ai/09-fine-tuning/02-interview-questions
  - What I Learned Preparing to Explain RAG vs. Fine-Tuning in an AI PM Interview. https://aipmguru.substack.com/p/what-i-learned-preparing-to-explain
  - Meta AI, "To fine-tune or not to fine-tune" (Aug 2024). https://ai.meta.com/blog/when-to-fine-tune-llms-vs-other-techniques/