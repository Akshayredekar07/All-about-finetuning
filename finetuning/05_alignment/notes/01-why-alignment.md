# **Why Alignment: Three Training Signals**

*Stage 05 Alignment and Post-Training, note 01 of 10. A trainer can be told three different things: copy this, prefer this over that, or try and get a score. This note shows what each signal says on one example, with every number worked by hand.*

---

## **1. The Running Example: Six Answers to One Request**

Priya types one request into an assistant that can call a tool.

```text
User: Book a cab for Tanvi to Pune airport at 6 am on 3 January 2027.
Tool: book_cab(rider: string, destination: string, pickup_time: string)
```

The correct call, in the Qwen3.5 format:

```text
<tool_call>
<function=book_cab>
<parameter=rider>
Tanvi
</parameter>
<parameter=destination>
Pune airport
</parameter>
<parameter=pickup_time>
2027-01-03T06:00
</parameter>
</function>
</tool_call>
```

Suppose a model produces six different answers to this request.

| id | answer | what is wrong | strict reward |
|---|---|---|---|
| r1 | the correct call | nothing | 1.0 |
| r2 | correct call, but time `T18:00` | wrong value: the cab comes 12 hours late | 0.1 |
| r3 | calls `book_taxi` | invented function | 0.0 |
| r4 | "Sure, I will book it." | no call | 0.0 |
| r5 | call with `</function>` missing | cannot be parsed | 0.0 |
| r6 | destination `Pune International Airport` | acceptable, but the strict checker rejects it | 0.1 |

The reward rule used here: **1.0** for an exact match, **0.1** for a parsable call to a declared function, **0.0** otherwise. This rule is a design choice for this project.

```mermaid
flowchart LR
    P["One prompt"] --> M["Model"]
    M --> A["r1 to r6"]
    A --> S["SFT: copy r1"]
    A --> D["DPO: r1 beats r2"]
    A --> R["GRPO: score each sample"]
```

**What you will learn**

1. What SFT, preference optimization and reinforcement learning each tell the model.
2. How to compute all three losses by hand, including the gradient.
3. Which signal fits which data, and where each one fails.

**Prerequisites:** probabilities, logarithms, cross-entropy and chat templates.

---

## **2. The Three Signals**

### **2.1 The definition in plain words, then formal**

**Plain words.** A **training signal** is the information that tells the model which way to change. SFT gives an answer to copy. Preference data gives a comparison. Reinforcement learning (RL) gives a score for an answer the model wrote itself.

**Formal.** Let $\pi_\theta(y \mid x)$ be the probability that the model with parameters $\theta$ gives answer $y$ to prompt $x$. The three signals are:

| signal | data per example | what training increases |
|---|---|---|
| SFT | $(x, y)$ | $\log \pi_\theta(y \mid x)$ |
| Preference | $(x, y_w, y_l)$ | the gap between $y_w$ and $y_l$, relative to a reference |
| RL | $(x)$ and a reward function $R$ | the expected reward of sampled answers |

### **2.2 SFT: copy this answer**

**Intuition.** A teacher writes the correct form once and the student practises writing exactly that.

**Precise statement.** Supervised fine-tuning (SFT) minimises the negative log-probability of each target token. Prompt tokens are masked out.

```text
row = { "prompt": [turns], "completion": [turns], "tools": [schemas] }
loss = mean of -log p(token) over completion tokens
```

**Worked example.** The target is r1. Section 5.3 computes the loss.

**Beginner trap.** Thinking SFT on r1 teaches that r2 is bad. SFT never sees r2. It raises the probability of r1, and r2 shares almost every token with r1, so r2 rises too until the differing token.

**When to use.** You have good example answers, or the model does not yet produce the right format.

### **2.3 Preference optimization: this one beats that one**

**Intuition.** Show two answers and point at the better one.

**Precise statement.** A **reference model** $\pi_{\text{ref}}$ is a frozen copy of the model from before preference training. Direct Preference Optimization (DPO) lowers its loss when the chosen answer gains more probability than the rejected one, both measured against the reference.

```text
row = { "prompt": [turns], "chosen": [turn], "rejected": [turn] }
```

**Worked example.** chosen = r1, rejected = r2. Section 5.4 computes the loss.

**Beginner trap.** Pairing r6 as chosen against r1 as rejected, or the reverse, because a checker said so. r6 is acceptable. Training against it teaches the model that a valid answer is wrong.

**When to use.** You can rank answers, and the model already produces mostly sensible ones.

### **2.4 Reinforcement learning: try, then get a score**

**Intuition.** The student writes four answers, the examiner marks each, and the student does more of what scored above average.

**Precise statement.** For each prompt the model samples $G$ answers. A reward function scores them. Group Relative Policy Optimization (GRPO) compares each score with the group mean.

```text
row = { "prompt": [turns] }  plus fields the reward function needs
reward = function(completion) returns a number
```

**Worked example.** Samples r1, r2, r4 and r1 again give rewards 1.0, 0.1, 0.0, 1.0. Section 5.6 turns these into advantages.

**Beginner trap.** Giving a large reward for "the call parses". r2 parses, so the model can collect reward while booking the wrong time.

**When to use.** A program can check answers, and the model already succeeds sometimes. If every sample fails, every reward is equal and nothing is learned.

### **2.5 Where distillation fits**

**Distillation** trains a small model (the student) to copy a large one (the teacher). It is mainly a way to get a signal, not a fourth kind of judgement: the teacher supplies answers or probabilities. Note 09 covers it.

### **2.6 Comparison and choosing**

| question | SFT | DPO | GRPO |
|---|---|---|---|
| Needs a written correct answer | yes | yes, the chosen one | no |
| Needs a bad answer | no | yes | no |
| Generates text during training | no | no | yes |
| Uses a reference model | no | yes | usually, for a KL penalty |
| Main risk | copies label errors | learns surface differences | exploits a weak checker |

A **KL penalty** punishes the model for drifting far from the reference.

```mermaid
flowchart TD
    Q["Can the model already produce a sensible call?"] -->|"rarely"| S["SFT"]
    Q -->|"often"| C["Can a program check the answer?"]
    C -->|"yes"| G["GRPO"]
    C -->|"no, but answers can be ranked"| D["DPO"]
```

This chart is a starting rule. Tool calling allows both DPO and GRPO, so this stage runs both and compares them.

---

## **3. Why Close Pairs Are Hard**

r1 and r2 differ in a few characters. Such a pair targets exactly the mistake you care about, but it has a known danger.

The DPO loss depends only on the **difference** between two log-ratios. It can fall while the chosen answer also becomes **less** likely, provided the rejected answer falls further. The Smaug paper (Pal et al., 2024) analyses pairs that differ in one token and reports that DPO lowered the log-probability of tokens after the differing one, in the preferred answer. Their fix, DPO-Positive, adds a penalty when the chosen answer drops below its reference probability.

**What this means for this project.**

- Log the chosen log-probability, not only the loss.
- Generate from the trained model and score the output.
- If the chosen log-probability falls steadily, lower the learning rate or mix in SFT rows before trying anything more complex.

The paper studied math and other tasks. Whether it happens on your tool calls is something to measure (cell 6).

---

## **4. The Same Signals on Math**

Arjun buys 3 notebooks at 45 rupees each and pays with 200 rupees. What is his change? The answer is $200 - 3 \times 45 = 65$.

| signal | what you provide |
|---|---|
| SFT | a full worked solution ending in 65 |
| DPO | a solution ending in 65 (chosen) and one ending in 155 (rejected) |
| GRPO | only the answer 65, used to score sampled solutions |

Math is used later for the GRPO variants, because its long answers make length effects visible.

**The compute cost of GRPO.** With 1,000 prompts, $G = 8$ and 100 tokens per answer:

$$1000 \times 8 \times 100 = \boxed{800{,}000} \text{ generated tokens per pass}$$

SFT and DPO read fixed text and generate none.

---

## **5. Math Notation, Explained Step by Step**

Cover the steps, calculate on paper, then compare with the boxed value.

### **5.1 Notation table**

| symbol | read aloud | meaning | in the running example |
|---|---|---|---|
| $x$ | x | prompt, including tool schemas | the cab request |
| $y$ | y | an answer | r1 to r6 |
| $y_t$ | y sub t | token number $t$ of the answer | one piece of the call |
| $T$ | T | tokens in the answer | 4 in the toy example |
| $\theta$ | theta | model parameters | the weights being trained |
| $\pi_\theta$ | pi theta | the model's probability | policy |
| $\pi_{\text{ref}}$ | pi ref | frozen reference probability | model before alignment |
| $y_w, y_l$ | y win, y lose | chosen and rejected answers | r1 and r2 |
| $\Delta$ | delta | difference of the two log-ratios | 1.5 |
| $\beta$ | beta | DPO strength parameter | 0.1 |
| $\sigma$ | sigma | $1/(1+e^{-z})$ | maps any number to 0 to 1 |
| $G$ | G | samples per prompt | 4 |
| $r_i$ | r sub i | reward of sample $i$ | 1.0 for r1 |
| $\mu, s$ | mu, s | group mean and standard deviation | 0.525, 0.4763 |
| $A_i$ | A sub i | advantage of sample $i$ | 0.997 |

### **5.2 Sequence log-probability**

$$\log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t})$$

**What it says.** The probability of a whole answer is the product of its token probabilities, so its logarithm is a sum.

**Worked example.** Four toy tokens with probabilities 0.9, 0.5, 0.2 and 0.8.

| token | $p$ | $\log p$ |
|---|---|---|
| 1 | 0.9 | -0.1054 |
| 2 | 0.5 | -0.6931 |
| 3 | 0.2 | -1.6094 |
| 4 | 0.8 | -0.2231 |

$$\log \pi = \boxed{-2.6311} \qquad \pi = 0.9 \times 0.5 \times 0.2 \times 0.8 = \boxed{0.072}$$

**Extreme case.** If every token has probability 1, the sum is 0. One token near probability 0 drives the sum far negative.

**Beginner trap.** Comparing sums of answers with different lengths as if they were equal in quality. Every extra token adds a negative number.

### **5.3 SFT loss**

$$\mathcal{L}_{\text{SFT}} = -\frac{1}{T}\sum_{t=1}^{T}\log \pi_\theta(y_t \mid x, y_{<t})$$

**What it says.** The average surprise of the model at the correct tokens.

**Worked example.**

$$\mathcal{L}_{\text{SFT}} = \frac{2.6311}{4} = \boxed{0.6578}$$

Token 3 contributes 1.6094 of the 2.6311, so it receives the largest correction.

**Beginner trap.** Dividing by prompt plus answer length. Only the unmasked tokens count.

### **5.4 DPO loss and its gradient**

$$\Delta = \big(\log\pi_\theta(y_w) - \log\pi_{\text{ref}}(y_w)\big) - \big(\log\pi_\theta(y_l) - \log\pi_{\text{ref}}(y_l)\big)$$

$$\mathcal{L}_{\text{DPO}} = -\log\sigma(\beta\Delta) = \log\big(1 + e^{-\beta\Delta}\big)$$

**What it says.** Reward the chosen answer for gaining on the reference more than the rejected answer does.

**Worked example.**

| | policy | reference | log-ratio |
|---|---|---|---|
| chosen r1 | -14.0 | -15.0 | 1.0 |
| rejected r2 | -13.0 | -12.5 | -0.5 |

$$\begin{aligned}
\Delta &= 1.0 - (-0.5) = 1.5 \\[6pt]
\beta\Delta &= 0.1 \times 1.5 = 0.15 \\[6pt]
\mathcal{L} &= \log(1 + e^{-0.15}) = \boxed{0.6210}
\end{aligned}$$

At the start, policy equals reference, so $\Delta = 0$ and $\mathcal{L} = \log 2 = \boxed{0.6931}$.

**Gradient.** Differentiate with respect to $\Delta$:

$$\frac{\partial \mathcal{L}}{\partial \Delta} = -\beta\,\sigma(-\beta\Delta)$$

$$= -0.1 \times \sigma(-0.15) = -0.1 \times 0.4626 = \boxed{-0.0463}$$

The sign is negative, so gradient descent increases $\Delta$.

**Important reading of this example.** r2 still has the higher raw log-probability (-13.0 against -14.0). A loss below 0.693 does not mean the model now prefers r1.

### **5.5 What beta does to the loss**

| $\beta$ | $\beta\Delta$ at $\Delta = 1.5$ | loss |
|---|---|---|
| 0.05 | 0.075 | 0.6564 |
| 0.1 | 0.15 | 0.6210 |
| 0.3 | 0.45 | 0.4932 |

In the DPO objective, $\beta$ controls the penalty for leaving the reference: a **higher** $\beta$ keeps the model **closer** to it. A larger $\beta$ reaches a low loss with a smaller $\Delta$. Do not compare raw loss values between runs with different $\beta$.

### **5.6 GRPO advantages**

$$\mu = \frac{1}{G}\sum_i r_i \qquad s = \sqrt{\frac{1}{G}\sum_i (r_i - \mu)^2} \qquad A_i = \frac{r_i - \mu}{s + \epsilon}$$

**What it says.** An answer is good only compared with the other answers to the same prompt. $\epsilon$ is a tiny number that prevents division by zero.

**Worked example.** Rewards 1.0, 0.1, 0.0, 1.0.

$$\mu = \frac{2.1}{4} = \boxed{0.525}$$

| sample | $r_i$ | $r_i - \mu$ | squared | $A_i$ |
|---|---|---|---|---|
| r1 | 1.0 | 0.475 | 0.2256 | 0.997 |
| r2 | 0.1 | -0.425 | 0.1806 | -0.892 |
| r4 | 0.0 | -0.525 | 0.2756 | -1.102 |
| r1 | 1.0 | 0.475 | 0.2256 | 0.997 |

$$s = \sqrt{0.9075 / 4} = \boxed{0.4763}$$

The table ignores $\epsilon$. TRL 1.20.0 uses the population standard deviation with $\epsilon = 10^{-4}$, so its first value is $0.475 / 0.4764 = 0.9970$. Its `scale_rewards` option can turn this division off.

**Extreme case.** Rewards 0, 0, 0, 0 give all advantages 0. The prompt costs generation time and teaches nothing.

**Beginner trap.** Believing GRPOTrainer runs plain GRPO by default. In TRL 1.20.0 the default `loss_type` is `dapo`.

### **5.7 How the advantage moves the model**

$$\mathcal{L}_{\text{PG}} = -\frac{1}{G}\sum_{i=1}^{G} A_i \,\overline{\log \pi_\theta}(o_i \mid x)$$

Here $o_i$ is sample $i$ and the bar means the average over its tokens. Positive $A_i$ pushes its probability up, negative pushes it down. This is the core idea only. Note 06 adds importance ratios, clipping and the KL penalty.

### **5.8 All formulas and answers**

| formula | input | answer |
|---|---|---|
| sequence log-probability | 0.9, 0.5, 0.2, 0.8 | -2.6311 |
| SFT loss | same | 0.6578 |
| DPO loss at start | $\Delta = 0$ | 0.6931 |
| DPO loss | $\Delta = 1.5$, $\beta = 0.1$ | 0.6210 |
| DPO gradient | same | -0.0463 |
| group mean | 1.0, 0.1, 0.0, 1.0 | 0.525 |
| group deviation | same | 0.4763 |
| generated tokens | 1000, 8, 100 | 800,000 |

---

## **6. Notebook Experiments on GPU**

These cells use `Qwen/Qwen3.5-0.8B` with a recent `transformers`. **They have not been run here**, because no GPU or model download was available. Run them in order. The weights are loaded in float32 to keep the one-step experiment simple.

### **Cell 1: environment**

```python
# Concept: environment record
# Variables: device = GPU name; MODEL = model id
# Logic: seed, then print versions and device
# Preconditions: a CUDA GPU
# Time: O(1)  Space: O(1)
# Dry run: import -> seed 42 -> versions printed
import torch
import transformers

torch.manual_seed(42)
MODEL = "Qwen/Qwen3.5-0.8B"
print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("device", torch.cuda.get_device_name(0))
```

### **Cell 2: the six answers and the reward**

```python
# Concept: tiered reward for one tool call
# Variables: GOLD = correct values; make = builds one call
# Logic: parse name and parameters, then give 1.0, 0.1 or 0.0
# Preconditions: all parameters of this tool are strings
# Time: O(n)  Space: O(n)
# Dry run: r2 -> name ok -> time differs -> 0.1
import re

GOLD = {"rider": "Tanvi", "destination": "Pune airport",
        "pickup_time": "2027-01-03T06:00"}

def make(name="book_cab", **change):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n"
                   for k, v in {**GOLD, **change}.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"

def reward(text):
    m = re.search(r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>", text, re.S)
    if not m or m.group(1) != "book_cab":
        return 0.0
    args = dict(re.findall(r"<parameter=(\w+)>\n(.*?)\n</parameter>", m.group(2), re.S))
    return 1.0 if {k: v.casefold() for k, v in args.items()} == {k: v.casefold() for k, v in GOLD.items()} else 0.1

ANSWERS = {"r1": make(), "r2": make(pickup_time="2027-01-03T18:00"),
           "r3": make(name="book_taxi"), "r4": "Sure, I will book it.",
           "r5": make().replace("</function>\n", ""),
           "r6": make(destination="Pune International Airport")}
print({k: reward(v) for k, v in ANSWERS.items()})
```

Expected: `{'r1': 1.0, 'r2': 0.1, 'r3': 0.0, 'r4': 0.0, 'r5': 0.0, 'r6': 0.1}`

### **Cell 3: model and prompt**

```python
# Concept: render the prompt with its tool schema
# Variables: TOOLS = JSON schema list; prompt_ids = tokens of the prompt
# Logic: load, then apply the model's own chat template
# Preconditions: cell 1 has run
# Time: O(parameters) to load  Space: O(parameters)
# Dry run: messages + tools -> template -> token ids
from transformers import AutoModelForMultimodalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForMultimodalLM.from_pretrained(MODEL, dtype=torch.float32).to("cuda").eval()

TOOLS = [{"type": "function", "function": {"name": "book_cab", "description": "Book a cab.",
          "parameters": {"type": "object", "required": list(GOLD),
                         "properties": {k: {"type": "string"} for k in GOLD}}}}]
ASK = "Book a cab for Tanvi to Pune airport at 6 am on 3 January 2027."
prompt = tok.apply_chat_template([{"role": "user", "content": ASK}], tools=TOOLS,
                                 tokenize=False, add_generation_prompt=True)
prompt_ids = tok(prompt, add_special_tokens=False).input_ids
print(prompt)
print("prompt tokens", len(prompt_ids))
```

### **Cell 4: log-probability of each answer**

```python
# Concept: sequence log-probability
# Variables: ids = prompt + answer; logp = per-token log-probabilities
# Logic: the logits at position t-1 predict token t; sum answer tokens only
# Preconditions: cell 3 has run
# Time: O(T * forward)  Space: O(T * vocabulary)
# Dry run: 4 answer tokens -> 4 log-probs -> one sum
from tqdm import tqdm

def seq_logp(answer):
    ans = tok(answer + "<|im_end|>", add_special_tokens=False).input_ids
    ids = torch.tensor([prompt_ids + ans], device="cuda")
    logp = model(input_ids=ids).logits[0, :-1].log_softmax(-1)
    picked = logp.gather(1, ids[0, 1:, None]).squeeze(1)
    return picked[-len(ans):].sum(), len(ans)

with torch.no_grad():
    for key, text in tqdm(ANSWERS.items()):
        total, n = seq_logp(text)
        print(key, f"sum {total.item():.2f}  per token {total.item() / n:.3f}  tokens {n}")
```

### **Cell 5: SFT loss on r1**

```python
# Concept: SFT loss, no weight update
# Variables: total = sum of log-probs of r1; n = token count
# Logic: negate and average
# Preconditions: cell 4 has run
# Time: O(forward)  Space: O(T * vocabulary)
# Dry run: sum -2.63 over 4 tokens -> loss 0.658
with torch.no_grad():
    total, n = seq_logp(ANSWERS["r1"])
print(f"SFT loss on r1: {-total.item() / n:.4f}")
```

### **Cell 6: one DPO step, watching both answers**

```python
# Concept: DPO loss and one gradient step
# Variables: ref_w, ref_l = frozen starting log-probs; opt = plain SGD
# Logic: record reference, step 3 times, print loss and both log-probs
# Preconditions: cell 4 has run; this changes the weights in memory
# Time: O(steps * forward and backward)  Space: O(parameters)
# Dry run: delta 0 -> loss 0.693 -> step -> delta rises
import torch.nn.functional as F

with torch.no_grad():
    ref_w, ref_l = seq_logp(ANSWERS["r1"])[0], seq_logp(ANSWERS["r2"])[0]
opt = torch.optim.SGD(model.parameters(), lr=1e-4)

for step in tqdm(range(4)):
    w, l = seq_logp(ANSWERS["r1"])[0], seq_logp(ANSWERS["r2"])[0]
    loss = -F.logsigmoid(0.1 * ((w - ref_w) - (l - ref_l)))
    print(f"step {step}  loss {loss.item():.4f}  chosen {w.item():.2f}  rejected {l.item():.2f}")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
```

Watch whether `chosen` rises or falls. Both are possible while the loss falls (section 3).

### **Cell 7: sample a group and compute advantages**

Reload the model (cell 3) first, so that cell 6 does not affect this result.

```python
# Concept: group sampling and advantages
# Variables: G = 8 samples; r = rewards; adv = advantages
# Logic: sample, score, subtract the mean, divide by the deviation
# Preconditions: freshly loaded model
# Time: O(G * new tokens)  Space: O(G * sequence length)
# Dry run: rewards [1, 0.1, 0, 1] -> [0.997, -0.892, -1.102, 0.997]
ids = torch.tensor([prompt_ids], device="cuda")
with torch.no_grad():
    out = model.generate(ids, do_sample=True, temperature=1.0, top_k=20,
                         num_return_sequences=8, max_new_tokens=200)
texts = tok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)
r = torch.tensor([reward(t) for t in texts])
adv = (r - r.mean()) / (r.std(correction=0) + 1e-4)
print("rewards", r.tolist())
print("advantages", [round(a, 3) for a in adv.tolist()])
```

If all eight rewards are 1.0, this prompt is too easy for GRPO.

### **6.1 Results table template**

| item | value |
|---|---|
| log-probability of r1 and r2 before training | |
| SFT loss on r1 | |
| loss at DPO step 0 and step 3 | |
| chosen log-probability at step 0 and step 3 | |
| share of 8 samples with reward 1.0 | |

### **6.2 Expected behavior (expected, not yet verified)**

- The DPO loss at step 0 is 0.6931, because policy equals reference.
- The loss falls over the steps. If it does not, check the sign of the loss.
- The values for r1 to r6 depend on the real model and will not match the toy numbers.

### **6.3 If you run out of memory**

1. Lower `num_return_sequences` to 4 in cell 7.
2. Run cell 6 with fewer trainable weights, for example through a LoRA adapter.
3. Restart the notebook to release memory held by earlier cells.

---

## **7. Pitfalls and Limits**

**Common pitfalls.**

1. **Reading loss as accuracy.** Always score generated answers.
2. **Easy pairs only.** r1 against r4 teaches "make a call". It teaches nothing about the time.
3. **Wrong labels.** A strict checker marks r6 wrong. Review rejected answers before using them.
4. **Paying for format.** A high reward for parsing lets r2 style answers win.
5. **Starting RL too early.** Equal rewards give zero advantage.
6. **Changing the template.** Training and evaluation must render prompts the same way.

**Where this note simplifies.**

- The DPO example uses invented log-probabilities.
- Section 5.7 leaves out clipping, importance ratios and the KL term.
- The advice on method choice is a heuristic, not a proven rule.

**Debugging checklist.**

- Did I print the rendered prompt and confirm the tool schema appears?
- Is the loss computed on answer tokens only?
- Do chosen and rejected share the same prompt?
- Is the reference really frozen?
- What share of GRPO groups have equal rewards?

---

## **8. Self-Test With Answers**

**Q1.** Token probabilities are 0.5 and 0.25. Find the SFT loss.

**Q2.** $\beta = 0.1$ and $\Delta = 0$. Find the DPO loss.

**Q3.** Rewards are 1, 0, 0, 1. Find the advantages, ignoring $\epsilon$.

**Q4.** Rewards are 0.1, 0.1, 0.1, 0.1. What is learned?

**Q5.** The DPO loss fell and accuracy fell too. Give one explanation.

**Answers.**

**A1.** $-(\log 0.5 + \log 0.25)/2 = (0.6931 + 1.3863)/2 =$ $\boxed{1.0397}$.

**A2.** $\log 2 =$ $\boxed{0.6931}$.

**A3.** $\mu = 0.5$, $s = 0.5$, so $\boxed{[1, -1, -1, 1]}$.

**A4.** Nothing from the advantage term, since all advantages are zero.

**A5.** The chosen answer lost probability, but the rejected answer lost more (section 3).

**Next:** note 02, Evaluation and Baseline.

---

## **9. Sources and Verification**

**Sources used.**

- DPO, Rafailov et al.: https://arxiv.org/abs/2305.18290
- GRPO (DeepSeekMath), Shao et al.: https://arxiv.org/abs/2402.03300
- Smaug, DPO-Positive, Pal et al.: https://arxiv.org/abs/2402.13228
- TRL 1.20.0 source (`grpo_config.py`, `grpo_trainer.py`): https://github.com/huggingface/trl/tree/v1.20.0
- Qwen3.5-0.8B model card: https://huggingface.co/Qwen/Qwen3.5-0.8B
- Qwen3.5-0.8B chat template: https://huggingface.co/Qwen/Qwen3.5-0.8B/raw/main/chat_template.jinja

**Verification note.** A script reproduced the hand-calculated numbers in sections 4 and 5, ran the reward function of cell 2, and checked every Python cell with `ast.parse`. The cells that need the model were not run.

**Corrections to the earlier material.**

- TRL 1.20.0 uses the population standard deviation for group scaling. The roadmap code uses `torch.std`, which by default is the sample version.
- A higher `beta` keeps the model closer to the reference. The older DPO math note states the opposite.

---

## **Appendix A. Glossary**

| term | meaning with the running example |
|---|---|
| **policy** | the model being trained |
| **reference model** | frozen copy used for comparison |
| **log-ratio** | policy log-probability minus reference log-probability |
| **rollout** | one sampled answer |
| **advantage** | how far a reward is above or below its group |
| **hard negative** | a rejected answer close to the chosen one, such as r2 |

## **Appendix B. Where the Numbers Come From**

- **Hand-calculated:** sections 4, 5 and 8.
- **Illustrative:** the toy token probabilities and the DPO log-probabilities.
- **Design choices:** the reward values 1.0, 0.1 and 0.0.