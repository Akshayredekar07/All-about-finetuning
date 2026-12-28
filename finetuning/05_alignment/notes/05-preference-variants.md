# **Preference Variants: IPO, KTO, SimPO, ORPO and Iterative DPO**

*Stage 05 Alignment and Post-Training, note 05 of 10. Each variant changes one thing in DPO: the loss shape, the data needed, the reference model, or where the data comes from. This note computes each on the same pair and shows how to run it in TRL 1.20.0.*

---

## **1. The Running Example**

The note 04 pair, with a length added so that per-token values can be computed.

| | chosen (06:00) | rejected (18:00) |
|---|---|---|
| summed log-probability, policy | -14.0 | -13.0 |
| summed log-probability, reference | -15.0 | -12.5 |
| log-ratio $\rho$ | 1.0 | -0.5 |
| tokens | 40 | 40 |
| mean log-probability, policy | -0.350 | -0.325 |

The numbers are invented for hand calculation.

```mermaid
flowchart TD
    Q["What do you have or lack?"] --> A["Noisy pairs: IPO"]
    Q --> B["Single answers marked good or bad: KTO"]
    Q --> C["No room for a reference model: SimPO"]
    Q --> D["No SFT stage yet: ORPO"]
    Q --> E["Old pairs used up: iterative DPO"]
```

**What you will learn**

1. What each variant changes and what it costs.
2. The numeric value of each loss on one example.
3. Which TRL class runs it, and which defaults to override.

---

## **2. Overview**

| method | data | reference | TRL 1.20.0 | stable |
|---|---|---|---|---|
| DPO | pairs | yes | `DPOTrainer` | yes |
| IPO | pairs | yes | `DPOTrainer`, `loss_type=["ipo"]` | yes |
| KTO | single labelled answers | yes | `KTOTrainer` | yes |
| SimPO | pairs | **no** | `CPOTrainer`, `loss_type="simpo"` | experimental |
| ORPO | pairs | **no** | `ORPOTrainer` | experimental |
| iterative DPO | fresh pairs each round | yes | `DPOTrainer` in a loop | yes |

Experimental classes are imported from `trl.experimental` and can change in any release. Pin the version.

---

## **3. IPO: a Target Gap Instead of an Endless Push**

### **3.1 Plain words, then formal**

**Plain words.** DPO keeps rewarding a wider gap. IPO aims for a gap of a chosen size and penalises overshooting too.

**Formal.** As implemented in TRL, with per-token mean log-ratios $\bar\rho$:

$$\mathcal{L}_{\text{IPO}} = \left((\bar\rho_w - \bar\rho_l) - \frac{1}{2\beta}\right)^2$$

### **3.2 Worked example**

$$\bar\rho_w = \frac{1.0}{40} = 0.025 \qquad \bar\rho_l = \frac{-0.5}{40} = -0.0125$$

With $\beta = 0.1$, the target is 5:

$$\mathcal{L}_{\text{IPO}} = (0.0375 - 5)^2 = \boxed{24.63}$$

**Reading it.** A target of 5 per token is large. $\beta = 1$ gives a target of 0.5 and a loss of 0.214. Sweep $\beta$ again for IPO, and never compare its loss with DPO's.

**Extreme case.** If the gap exceeds the target, the loss rises and training narrows the gap.

**When to use.** Noisy labels where DPO keeps widening gaps on wrong pairs. This is the motivation, not a guaranteed win.

---

## **4. KTO: Good or Bad, No Pairs**

### **4.1 Plain words, then formal**

**Plain words.** Each answer gets a thumb up or down. The model is pushed up or down compared with a baseline level.

**Formal.** For a label "desirable" or not, with $z$ an estimate of the KL drift:

$$\ell_{\text{good}} = w_g\big(1 - \sigma(\beta(\rho - z))\big) \qquad \ell_{\text{bad}} = w_b\big(1 - \sigma(\beta(z - \rho))\big)$$

KTO is motivated by Kahneman and Tversky's work on how people weigh gains and losses.

### **4.2 Worked example**

$\beta = 0.1$, $z = 0.2$, weights 1:

$$\ell_{\text{good}} = 1 - \sigma(0.08) = \boxed{0.480} \qquad \ell_{\text{bad}} = 1 - \sigma(0.07) = \boxed{0.483}$$

### **4.3 Class balance**

Aim for $N_g w_g \approx N_b w_b$. With 6,000 good and 2,000 bad rows, keep $w_g = 1$ and set $w_b = 3$.

**Requirement.** `per_device_train_batch_size` must be greater than 1, because TRL estimates $z$ by mismatching prompts and answers inside the batch.

**Beginner trap.** Turning pairs into labels and expecting an improvement. The pairing is information, and KTO throws it away.

**When to use.** Real logs with thumbs up and down.

---

## **5. SimPO: No Reference Model**

### **5.1 Plain words, then formal**

**Plain words.** Compare the average confidence in each answer, and require the chosen one to win by a margin.

**Formal.** With mean log-probabilities $\bar s$ and margin $\gamma$:

$$\mathcal{L}_{\text{SimPO}} = -\log\sigma\big(\beta(\bar s_w - \bar s_l) - \gamma\big)$$

### **5.2 Worked example**

$\beta = 2$, $\gamma = 0.5$:

$$\beta(\bar s_w - \bar s_l) - \gamma = 2 \times (-0.025) - 0.5 = -0.55$$

$$\mathcal{L}_{\text{SimPO}} = \log(1 + e^{0.55}) = \boxed{1.005}$$

**Why the mean.** A sum favours short answers, since each token adds a negative number.

**TRL defaults to override.** `CPOConfig` defaults to `beta=0.1` and `cpo_alpha=1.0`. The second adds a supervised loss on the chosen answer. For SimPO as written above, set `cpo_alpha=0.0` and choose `beta` and `simpo_gamma` deliberately.

**When to use.** Memory is tight, or length bias is a problem. Without a reference, watch capability checks closely.

---

## **6. ORPO: SFT and Preference in One Loss**

### **6.1 Plain words, then formal**

**Plain words.** Learn to write the chosen answer, and at the same time make it more likely than the rejected one.

**Formal.** With $P = \exp(\bar s)$ and weight $\lambda$, called `beta` in TRL:

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w) - \lambda \log\sigma\left(\log\frac{P_w/(1-P_w)}{P_l/(1-P_l)}\right)$$

### **6.2 Worked example**

| | $P$ | odds $P/(1-P)$ |
|---|---|---|
| chosen | 0.7047 | 2.386 |
| rejected | 0.7225 | 2.604 |

$$\text{log odds ratio} = \log\frac{2.386}{2.604} = -0.0873$$

$$\mathcal{L} = 0.350 + 0.1 \times 0.7377 = \boxed{0.424}$$

**When to use.** You have pairs and have not done SFT yet. Here you already have an SFT model, so ORPO is a comparison run.

---

## **7. Iterative DPO and Reward Models**

**Plain words.** After training, the model makes new mistakes. Collect those and train again.

```mermaid
flowchart LR
    M["Current model"] --> S["Sample train prompts"]
    S --> V["Verifier labels"]
    V --> P["New pairs"]
    P --> T["DPO"]
    T --> M
```

For this project the verifier labels the samples, so each round is: merge the adapter, rerun the note 03 scripts with the new model, train again.

**Stop rule.** Stop when validation accuracy does not improve beyond the paired interval, or after three rounds. Three is a project choice.

**When there is no verifier**, train a **reward model** that gives each answer a score $s$, using `RewardTrainer`:

$$\mathcal{L}_{\text{RM}} = -\log\sigma(s_w - s_l)$$

With $s_w = 2$ and $s_l = 0.5$ the loss is $\boxed{0.201}$. A reward model can be wrong with confidence, so check a sample by hand.

---

## **8. Code**

### **8.1 File: `labs/03_dpo/to_kto.py`**

```python
# Concept: pairs to unpaired labels
# Variables: seen = rows already written
# Logic: chosen becomes True, rejected becomes False, duplicates dropped
# Preconditions: pairs.jsonl from note 03
# Time: O(pairs)  Space: O(unique rows)
# Dry run: 2 pairs sharing a chosen -> 1 True row and 2 False rows
import json

seen = set()
with open("pairs.jsonl", encoding="utf-8") as src, \
     open("kto.jsonl", "w", encoding="utf-8") as out:
    for line in src:
        p = json.loads(line)
        for text, label in ((p["chosen"], True), (p["rejected"], False)):
            if (p["prompt"], text) in seen:
                continue
            seen.add((p["prompt"], text))
            out.write(json.dumps({"prompt": p["prompt"], "completion": text,
                                  "label": label}, ensure_ascii=False) + "\n")
```

### **8.2 File: `labs/03_dpo/train_variant.py`**

Not run here. Start each variant with a 20-step smoke test.

```python
# Concept: one launcher for four variants
# Variables: name = variant; common = shared settings
# Logic: pick the config, trainer and data, then train one LoRA adapter
# Preconditions: pairs.jsonl or kto.jsonl already length-filtered
# Time: O(steps * tokens)  Space: O(model + adapter)
# Dry run: "simpo" -> CPOConfig -> CPOTrainer -> adapter saved
import sys

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

name = sys.argv[1]
MODEL = "path/to/merged-sft"
common = dict(output_dir=f"runs/{name}", max_length=2048, learning_rate=1e-5,
              num_train_epochs=1, per_device_train_batch_size=4,
              gradient_accumulation_steps=4, logging_steps=10, bf16=True,
              gradient_checkpointing=True, report_to="none", seed=42)

if name == "ipo":
    from trl import DPOConfig as Config, DPOTrainer as Trainer
    extra = dict(loss_type=["ipo"], beta=1.0)
elif name == "kto":
    from trl import KTOConfig as Config, KTOTrainer as Trainer
    extra = dict(beta=0.1)
elif name == "simpo":
    from trl.experimental.cpo import CPOConfig as Config, CPOTrainer as Trainer
    extra = dict(loss_type="simpo", beta=2.0, simpo_gamma=0.5, cpo_alpha=0.0)
elif name == "orpo":
    from trl.experimental.orpo import ORPOConfig as Config, ORPOTrainer as Trainer
    extra = dict(beta=0.1)
else:
    raise SystemExit("use: ipo, kto, simpo or orpo")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
path = "kto.jsonl" if name == "kto" else "pairs.jsonl"
data = load_dataset("json", data_files=path, split="train")
keep = ["prompt", "completion", "label"] if name == "kto" else ["prompt", "chosen", "rejected"]
lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")

trainer = Trainer(model=model, args=Config(**common, **extra), processing_class=tok,
                  train_dataset=data.select_columns(keep), peft_config=lora)
trainer.train()
trainer.save_model(f"runs/{name}/final")
```

The `beta` and margin values are starting points I chose. TRL's progress bar uses tqdm.

---

## **9. Comparing Fairly**

| rule | why |
|---|---|
| same prompts, seed and adapter size | only the method should differ |
| tune each method with the same number of runs | a tuned method beats an untuned one |
| select on validation accuracy | loss values are on different scales |
| paired test against DPO | small gaps are often noise |

| run | val accuracy | gained against DPO | lost | p-value | mean tokens | GPU minutes |
|---|---|---|---|---|---|---|
| DPO | | | | | | |
| IPO | | | | | | |
| KTO | | | | | | |
| SimPO | | | | | | |
| ORPO | | | | | | |

**Minimum for the exit criterion:** DPO alone. Add IPO next. Treat KTO, SimPO and ORPO as learning runs.

---

## **10. Pitfalls and Limits**

1. Reusing DPO's `beta` for another method. It means something different in each.
2. Keeping `cpo_alpha` at its default and calling the run SimPO.
3. KTO with batch size 1, or with unbalanced labels and equal weights.
4. Leaving experimental trainers unpinned.
5. Iterating on validation or test prompts.

---

## **11. Self-Test With Answers**

**Q1.** Which methods here need no reference model?

**Q2.** $\beta = 0.5$ in IPO. What is the target gap?

**Q3.** 900 good and 300 bad rows. Which weight balances them?

**Q4.** Why does SimPO use mean log-probability?

**Answers.**

**A1.** SimPO and ORPO.

**A2.** $1/(2 \times 0.5) =$ $\boxed{1}$.

**A3.** A weight of 3 on the bad rows.

**A4.** To reduce the effect of answer length.

**Next:** note 06, GRPO.

---

## **12. Sources and Verification**

- IPO: https://arxiv.org/abs/2310.12036
- KTO: https://arxiv.org/abs/2402.01306
- SimPO: https://arxiv.org/abs/2405.14734
- ORPO: https://arxiv.org/abs/2403.07691
- TRL 1.20.0 trainers: https://github.com/huggingface/trl/tree/v1.20.0

**Verification note.** Formulas were checked against the TRL 1.20.0 source, not re-read from the four papers. The worked numbers and `to_kto.py` were run. `train_variant.py` was only syntax checked.

## **Appendix. Glossary**

| term | meaning |
|---|---|
| **unpaired** | each answer is labelled on its own |
| **margin** | the gap the loss asks for |
| **odds** | $P/(1-P)$ |
| **reward model** | a model that outputs a score for an answer |