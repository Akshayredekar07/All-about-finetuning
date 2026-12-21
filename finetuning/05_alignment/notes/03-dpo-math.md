# **03 — DPO Math**

## **From RLHF to DPO**

Classical RLHF optimizes:

```
max_π  E[reward(x, y)] - β · KL(π || π_ref)
```

This requires: a reward model, PPO, a value critic, and a reference model. Four networks in VRAM.

DPO shows this has a **closed-form solution**. The optimal policy can be written analytically, and the reward model can be eliminated entirely. The result:

## **The DPO loss**

```
L_DPO = -E[(x, y_w, y_l)] log σ(
    β · [log(π(y_w|x)/π_ref(y_w|x)) - log(π(y_l|x)/π_ref(y_l|x))]
)
```

Where:
- `π` = policy model (being trained)
- `π_ref` = reference model (frozen SFT checkpoint)
- `y_w` = chosen (winner) completion
- `y_l` = rejected (loser) completion
- `β` = temperature parameter controlling deviation from reference
- `σ` = sigmoid function

## **What each term does**

| Term | Meaning |
|---|---|
| `log(π(y_w|x)/π_ref(y_w|x))` | How much the policy increased probability of the chosen answer vs reference |
| `log(π(y_l|x)/π_ref(y_l|x))` | How much the policy increased probability of the rejected answer vs reference |
| Their difference | The **implicit reward margin** — chosen should go up, rejected should go down |
| `β` | Scales the margin. Higher β = stronger preference signal |
| `log σ(...)` | Squashes the margin into a probability; loss is negative log-likelihood |

## **The beta hyperparameter**

`beta` is the single most important DPO hyperparameter:

| beta | Behavior | When to use |
|---|---|---|
| 0.01 - 0.05 | Stays very close to reference | Small, high-quality preference dataset |
| 0.1 | Paper default, balanced | Most cases — start here |
| 0.5 - 1.0 | Deviates significantly | Large dataset, strong preference signal |

Too low → model barely changes. Too high → model forgets SFT knowledge (catastrophic forgetting).

## **DPO with LoRA**

DPO works with PEFT. The reference model is the base model + frozen LoRA adapter (your SFT result). The policy is the base model + trainable LoRA adapter.

```python
from trl import DPOConfig, DPOTrainer
from peft import LoraConfig

lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear")

config = DPOConfig(
    beta=0.1,
    learning_rate=5e-6,          # lower than SFT — fine-tuning, not learning from scratch
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=1,           # DPO needs fewer epochs than SFT
    peft_config=lora,             # LoRA on the policy
    # reference model is auto-created from the base + frozen adapter
)

trainer = DPOTrainer(
    model="your-sft-adapter",     # your SFT checkpoint
    args=config,
    train_dataset=preference_data,
)
```

## **Learning rate for DPO**

DPO learning rates are typically **5-10x lower** than SFT:

| Stage | Typical LR |
|---|---|
| SFT | 1e-4 to 2e-4 |
| DPO | 5e-6 to 1e-5 |

DPO is fine-tuning an already-aligned model, not teaching new knowledge. Large LRs destroy the SFT behavior.

## **Monitoring DPO training**

Watch these metrics:

| Metric | What it tells you |
|---|---|
| `rewards/chosen` | Implicit reward of chosen answers — should increase |
| `rewards/rejected` | Implicit reward of rejected answers — should decrease |
| `rewards/margins` | chosen - rejected — should increase steadily |
| `logps/chosen` | Log-prob of chosen — should stay stable or increase slowly |
| `logps/rejected` | Log-prob of rejected — should decrease |

If `rewards/margins` explodes (>10), beta is too high or LR is too high. If it barely moves, beta is too low.