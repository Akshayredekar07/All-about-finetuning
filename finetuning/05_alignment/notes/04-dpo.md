# **Direct Preference Optimization (DPO)**

*Stage 05 Alignment and Post-Training, note 04 of 10. DPO turns pairs of answers into a simple classification loss, with no reward model and no sampling during training. This note derives it, works it by hand, and trains it on the pairs from note 03.*

---

## **1. The Running Example**

The pair from note 03, built from Priya's cab request:

| | answer | log-probability now | log-probability in reference |
|---|---|---|---|
| chosen $y_w$ | time `06:00` | -14.0 | -15.0 |
| rejected $y_l$ | time `18:00` | -13.0 | -12.5 |

The numbers are invented for hand calculation.

```mermaid
flowchart LR
    P["Pair: chosen, rejected"] --> M["Policy: trainable"]
    P --> R["Reference: frozen"]
    M --> D["Difference of log-ratios"]
    R --> D
    D --> L["Loss: -log sigmoid"]
    L --> M
```

**What you will learn**

1. Where the DPO loss comes from and what `beta` does.
2. How TRL builds the reference, and which defaults can damage a run.
3. How to train, read the logs, and decide whether it helped.

**Prerequisites:** notes 01 to 03, LoRA.

---

## **2. From a Reward to a Loss**

### **2.1 The definition in plain words, then formal**

**Plain words.** Make the better answer gain on the worse one, without letting the model drift far from where it started.

**Formal.** Alignment with a penalty for drifting seeks the policy that maximises

$$\mathbb{E}_{y \sim \pi}\big[r(x, y)\big] - \beta\, \mathrm{KL}\big(\pi(\cdot \mid x)\,\|\,\pi_{\text{ref}}(\cdot \mid x)\big)$$

where $r$ is a reward and **KL** measures how different two probability distributions are.

### **2.2 The derivation in four steps**

**Step 1. The best policy for a given reward** is

$$\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y \mid x)\,\exp\!\left(\frac{r(x,y)}{\beta}\right)$$

$Z(x)$ is the number that makes the probabilities sum to 1.

**Step 2. Solve for the reward.**

$$r(x,y) = \beta \log\frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

**Step 3. Model the preference** with Bradley-Terry: the chance that $y_w$ beats $y_l$ is

$$P(y_w \succ y_l \mid x) = \sigma\big(r(x,y_w) - r(x,y_l)\big)$$

**Step 4. Substitute.** $\beta \log Z(x)$ appears in both rewards and cancels. Taking the negative log-likelihood gives

$$\boxed{\mathcal{L}_{\text{DPO}} = -\log\sigma\Big(\beta\Big[\log\tfrac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log\tfrac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big]\Big)}$$

No reward model and no sampling are needed.

---

## **3. Math Notation, Explained Step by Step**

### **3.1 Notation table**

| symbol | meaning | example |
|---|---|---|
| $\pi_\theta$, $\pi_{\text{ref}}$ | policy and reference | trainable and frozen |
| $\beta$ | drift penalty strength | 0.1 |
| $\rho_w$, $\rho_l$ | log-ratios of chosen and rejected | 1.0, -0.5 |
| $\Delta = \rho_w - \rho_l$ | difference | 1.5 |
| $\sigma$ | sigmoid | $\sigma(0.15) = 0.5374$ |

### **3.2 One pair by hand**

$$\begin{aligned}
\rho_w &= -14.0 - (-15.0) = 1.0 \\[6pt]
\rho_l &= -13.0 - (-12.5) = -0.5 \\[6pt]
\Delta &= 1.5 \\[6pt]
\mathcal{L} &= -\log\sigma(0.15) = \boxed{0.6210}
\end{aligned}$$

### **3.3 What gets pushed, and how hard**

$$\frac{\partial\mathcal{L}}{\partial \log\pi_\theta(y_w)} = -\beta\,\sigma(-\beta\Delta) \qquad \frac{\partial\mathcal{L}}{\partial \log\pi_\theta(y_l)} = +\beta\,\sigma(-\beta\Delta)$$

With the numbers above: $0.1 \times 0.4626 = \boxed{0.0463}$, pushing chosen up and rejected down with equal strength.

| $\Delta$ | strength | reading |
|---|---|---|
| -20 | 0.0881 | badly wrong pair, strong push |
| 0 | 0.0500 | start of training |
| 20 | 0.0119 | already separated, weak push |

**Beginner trap.** Equal strength on log-probabilities does not mean the chosen one rises. Both answers share parameters, and both log-probabilities can fall.

### **3.4 What beta does**

Take two possible answers, a reference that gives each 0.5, and rewards 1 and 0. Step 1 of section 2.2 gives the best probability of the first answer:

$$\pi^*_1 = \frac{e^{1/\beta}}{e^{1/\beta} + 1}$$

| $\beta$ | $\pi^*_1$ | reading |
|---|---|---|
| 10 | 0.525 | stays near the reference |
| 1 | 0.731 | moves part of the way |
| 0.1 | 0.99995 | almost ignores the reference |

**Higher `beta` means closer to the reference.** This describes the best policy of the objective. A short training run does not reach it, so also measure the effect.

---

## **4. The Reference Model in TRL 1.20.0**

| what you pass | reference used |
|---|---|
| full model, no `peft_config` | a frozen copy of the model |
| merged model and a new `peft_config` | adapters disabled, so the merged model |
| a `PeftModel` with a loaded adapter | normally a frozen copy of that adapter, named `ref` |

**Exception in the third row:** with PEFT older than 0.20.0 and a LoRA config that uses `target_parameters`, TRL warns and uses the base model. This corrects an earlier, broader warning that a loaded adapter can make the base model the reference.

**This project** merges the SFT adapter first and adds a new LoRA adapter. The reference is then clearly your SFT model, and the DPO change stays in a separate adapter.

---

## **5. Defaults That Matter**

| setting | TRL 1.20.0 default | why it matters |
|---|---|---|
| `max_length` | 1024 | **longer rows are cut from the end, which removes the answer** |
| `beta` | 0.1 | see section 3.4 |
| `learning_rate` | 1e-6 | may be very slow for a small adapter |
| `loss_type` | `["sigmoid"]` | standard DPO |
| `disable_dropout` | True | both models are compared without dropout |

Tool schemas make prompts long. Measure lengths and drop rows that do not fit, before training.

---

## **6. Code**

### **6.1 File: `labs/03_dpo/dpo_loss.py`**

```python
# Concept: DPO loss from summed log-probabilities
# Variables: pw, pl = policy; rw, rl = reference; beta = strength
# Logic: difference of log-ratios, then negative log-sigmoid
# Preconditions: each tensor has shape (batch,)
# Time: O(batch)  Space: O(batch)
# Dry run: (-14, -13, -15, -12.5) -> delta 1.5 -> 0.621
import torch
import torch.nn.functional as F

def dpo_loss(pw, pl, rw, rl, beta=0.1):
    delta = (pw - rw) - (pl - rl)
    return -F.logsigmoid(beta * delta).mean()

if __name__ == "__main__":
    t = lambda v: torch.tensor([v], dtype=torch.float64)
    value = dpo_loss(t(-14.0), t(-13.0), t(-15.0), t(-12.5))
    assert abs(value.item() - 0.620957) < 1e-5
    print("ok", round(value.item(), 4))
```

### **6.2 File: `labs/03_dpo/train_dpo.py`**

Not run here. TRL documents causal language models for this trainer. Whether Qwen3.5 loads cleanly through `AutoModelForCausalLM` is unverified, so run a 20-step smoke test first.

```python
# Concept: LoRA DPO on top of the merged SFT model
# Variables: MAX_LEN = token limit; fits = row filter
# Logic: load, filter long rows, train, save the adapter
# Preconditions: train_pairs.jsonl and val_pairs.jsonl use different prompts
# Time: O(steps * tokens)  Space: O(model + adapter)
# Dry run: 8000 pairs, batch 4, accumulation 4 -> 500 updates per epoch
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

MODEL, MAX_LEN = "path/to/merged-sft", 2048
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)

data = load_dataset("json", data_files={"train": "train_pairs.jsonl",
                                        "val": "val_pairs.jsonl"})

def fits(row):
    size = lambda s: len(tok(s, add_special_tokens=False).input_ids)
    return size(row["prompt"]) + max(size(row["chosen"]), size(row["rejected"])) <= MAX_LEN

before = {k: len(v) for k, v in data.items()}
data = data.filter(fits).select_columns(["prompt", "chosen", "rejected"])
print("rows before", before, "after", {k: len(v) for k, v in data.items()})

args = DPOConfig(
    output_dir="dpo-beta0.1", beta=0.1, max_length=MAX_LEN,
    learning_rate=1e-5, num_train_epochs=1, warmup_steps=25,
    per_device_train_batch_size=4, gradient_accumulation_steps=4,
    per_device_eval_batch_size=4, eval_strategy="steps", eval_steps=50,
    logging_steps=10, save_steps=100, bf16=True,
    gradient_checkpointing=True, report_to="none", seed=42,
)
lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")

trainer = DPOTrainer(model=model, args=args, train_dataset=data["train"],
                     eval_dataset=data["val"], processing_class=tok, peft_config=lora)
trainer.model.print_trainable_parameters()
trainer.train()
trainer.save_model("dpo-beta0.1/final")
```

The learning rate of 1e-5 is a starting point for a LoRA adapter. Compare it with 5e-6 and 2e-5. On a T4, which lacks native bfloat16, use `bf16=False` and load in float32.

For `val_pairs.jsonl`, build pairs from validation rows with the note 03 scripts. These are for monitoring only and never enter training.

### **6.3 File: `labs/03_dpo/check_parity.py`**

Run this after `train_dpo.py` in the same session. It compares your loss with TRL's on one batch.

```python
# Concept: parity check against the library
# Variables: batch = one preference batch; half 1 chosen, half 2 rejected
# Logic: compute summed log-probs with and without the adapter
# Preconditions: trainer exists; completion_mask marks answer tokens
# Time: O(batch * tokens)  Space: O(batch * tokens * vocabulary)
# Dry run: 4 pairs -> 8 rows -> 4 chosen and 4 rejected sums
import torch

from dpo_loss import dpo_loss

batch = trainer._prepare_inputs(next(iter(trainer.get_train_dataloader())))
model = trainer.model.eval()

def summed_logp():
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                use_cache=False)
    logp = out.logits[:, :-1].float().log_softmax(-1)
    picked = logp.gather(-1, batch["input_ids"][:, 1:, None]).squeeze(-1)
    return (picked * batch["completion_mask"][:, 1:]).sum(-1)

with torch.no_grad():
    theirs = trainer.compute_loss(model, batch)
    pw, pl = summed_logp().chunk(2)
    with model.disable_adapter():
        rw, rl = summed_logp().chunk(2)
    mine = dpo_loss(pw, pl, rw, rl, beta=trainer.args.beta)

print("mine", mine.item(), "trl", theirs.item())
assert abs(mine.item() - theirs.item()) < 1e-2
```

It uses a private method, `_prepare_inputs`, and may need changes in another TRL version.

### **6.4 Evaluation**

Merge the adapter (`model.merge_and_unload()`), save it, and run the lab 01 `evaluate.py` on that folder. Compare with the SFT baseline using `paired_report`.

---

## **7. Reading the Training Logs**

| log | meaning | healthy sign |
|---|---|---|
| `loss` | DPO loss | starts near 0.693 and falls |
| `rewards/chosen` | $\beta \times \rho_w$ | rises or stays near 0 |
| `rewards/rejected` | $\beta \times \rho_l$ | falls |
| `rewards/margins` | chosen minus rejected | rises |
| `rewards/accuracies` | share with positive margin | rises above 0.5 |
| `logps/chosen` | summed log-probability | does not collapse |

In the running example, the logs would show rewards 0.1 and -0.05, margin 0.15.

| symptom | likely cause | try |
|---|---|---|
| loss stays at 0.693 | adapter not training, or answers cut off | check trainable parameters and lengths |
| training accuracy near 1.0, validation flat | memorised pairs | more pairs, higher `beta`, fewer steps |
| `logps/chosen` falls steadily | preference gap bought by lowering both | lower learning rate, add SFT loss, check pairs |
| output length changes a lot | length bias in pairs | inspect the length ratio from note 03 |
| no-call accuracy drops | no refusal pairs | add them |

To add an SFT term in TRL: `loss_type=["sigmoid", "sft"]` with `loss_weights=[1.0, 0.1]`. The weight 0.1 is a starting value. It is not guaranteed to stop the chosen log-probability from falling.

---

## **8. Experiments and Lab 03 Tasks**

1. Run `dpo_loss.py`, then a 20-step smoke test.
2. Run the parity check.
3. Train with `beta` 0.05, 0.1 and 0.3, changing nothing else.
4. Train one IPO run (`loss_type=["ipo"]`).
5. Choose one run using **validation** generations, not loss.
6. Evaluate that run once on the locked test set, BFCL, no-call rows and GSM8K.
7. Write one paragraph on what went wrong.

| run | val accuracy | gained | lost | p-value | chosen logp change | mean tokens |
|---|---|---|---|---|---|---|
| SFT baseline | | | | | | |
| beta 0.05 | | | | | | |
| beta 0.1 | | | | | | |
| beta 0.3 | | | | | | |
| IPO | | | | | | |

**Done when:** the table is filled, the chosen run's regression table is complete, and a failed result is reported as failed.

**A note on IPO's `beta`.** TRL 1.20.0 averages the IPO log-ratios **per token** and targets a gap of $1/(2\beta)$. At $\beta = 0.1$ the target is 5 per token. It does not mean the same as DPO's `beta`, and the loss values are not comparable.

---

## **9. Pitfalls and Limits**

1. **Truncated answers** because of the `max_length` default.
2. **A different prompt format** in training and evaluation.
3. **Choosing a run by loss or `rewards/accuracies`.** Neither measures generation accuracy.
4. **Too many steps** on a small pair set.
5. **Changing several settings at once** in a sweep.
6. **Expecting a large gain.** If most errors come from missing knowledge, pairs may not fix them.

**Limits of DPO.** It learns only from the pairs given. It never tries its own answers during training. Note 06 covers GRPO, which does.

---

## **10. Self-Test With Answers**

**Q1.** Why does $Z(x)$ disappear?

**Q2.** $\rho_w = -1$, $\rho_l = -4$. Did the model improve on both?

**Q3.** Find the loss for Q2 with $\beta = 0.1$.

**Q4.** Which `beta` stays closer to the reference, 0.05 or 0.3?

**Answers.**

**A1.** It depends only on the prompt, so it is the same in both rewards and subtracts out.

**A2.** No. Both became less likely than in the reference. Only the gap improved.

**A3.** $\Delta = 3$, so $\log(1 + e^{-0.3}) =$ $\boxed{0.554}$.

**A4.** 0.3.

**Next:** note 05, Preference Variants.

---

## **11. Sources and Verification**

- DPO, Rafailov et al.: https://arxiv.org/abs/2305.18290
- Smaug, DPO-Positive: https://arxiv.org/abs/2402.13228
- Tools Inside-Out (preprint): https://arxiv.org/abs/2612.35696
- TRL 1.20.0 `dpo_trainer.py` and `dpo_config.py`: https://github.com/huggingface/trl/tree/v1.20.0

**Verification note.** The hand-calculated numbers were reproduced by script. All three Python files were only syntax checked, because PyTorch could not be installed here. Run `dpo_loss.py` first; its built-in assert checks the worked example.

## **Appendix. Glossary**

| term | meaning |
|---|---|
| **policy** | the model being trained |
| **reference** | the frozen model it is compared with |
| **log-ratio** | policy minus reference log-probability |
| **margin** | chosen reward minus rejected reward |
| **adapter** | the small set of LoRA weights |