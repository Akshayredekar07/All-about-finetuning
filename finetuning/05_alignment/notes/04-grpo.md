# **04 — GRPO: Group Relative Policy Optimization**

## **Why GRPO replaced PPO for reasoning**

PPO needs four models in VRAM: policy, reference, reward, and **critic** (value function). For a 7B model that's ~28 GB minimum. The critic estimates expected reward — but it's expensive and unstable.

GRPO (Shao et al., 2024, DeepSeekMath) removes the critic. Instead of predicting expected reward, it samples **G rollouts per prompt** and uses the **group mean** as the baseline.

## **The procedure**

For each prompt `q`:

1. Sample `G` responses `{o_1, ..., o_G}` (typically G=8 to 64)
2. Score each: `r_i = verifier(o_i, ground_truth)`
3. Compute advantage: `A_i = (r_i - mean(r)) / std(r)`
4. Policy gradient update with KL regularization against reference

**No critic. ~30-50% less memory than PPO. Less hyperparameter-sensitive.**

## **Worked example**

G=4 rollouts, rewards `r = [1, 0, 0, 1]`:

```
mean(r) = 0.5
deviations = [0.5, -0.5, -0.5, 0.5]
std(r) = 0.5
advantages A = [1, -1, -1, 1]
```

If all rewards are equal, every deviation is zero — the group contributes **no gradient**. This is why reward variance within a group matters.

## **GRPO vs PPO**

| | PPO | GRPO |
|---|---|---|
| Models in VRAM | 4 (policy, ref, reward, critic) | 2-3 (policy, ref, rollouts) |
| Baseline | Learned critic | Group mean |
| Memory (7B) | ~28 GB min | ~18-20 GB |
| Hyperparameter sensitivity | High | Lower |
| TRL support | `PPOTrainer` **removed** | `GRPOTrainer` stable |
| Best for | Legacy RLHF | Reasoning, math, code |

## **Training with GRPO in TRL**

```python
from trl import GRPOConfig, GRPOTrainer

def math_reward(completions, answer, **kwargs):
    """1.0 if completion contains the correct answer, 0.0 otherwise."""
    import re
    rewards = []
    for completion, correct in zip(completions, answer):
        match = re.search(r"\\boxed\{([^}]+)\}", completion)
        if not match:
            rewards.append(0.0)
            continue
        try:
            rewards.append(1.0 if abs(float(match.group(1)) - float(correct)) < 1e-3 else 0.0)
        except ValueError:
            rewards.append(0.0)
    return rewards

trainer = GRPOTrainer(
    model="Qwen/Qwen3-1.7B",
    reward_funcs=math_reward,
    args=GRPOConfig(
        output_dir="./grpo-model",
        num_generations=8,       # G rollouts per prompt
        max_new_tokens=512,      # drives rollout cost linearly
        beta=0.04,               # KL coefficient against reference
        learning_rate=1e-6,      # far lower than SFT
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        bf16=True,
    ),
    train_dataset=dataset,       # {prompt, answer} rows
)
trainer.train()
```

## **Configuration reference**

| Knob | Typical | Why |
|---|---|---|
| `num_generations` (G) | 8 | 4 is cheaper, 16 gives smoother baseline |
| `beta` (KL) | 0.04 | Higher pins policy to reference |
| Learning rate | 1e-6 to 5e-6 | Far lower than SFT |
| `max_new_tokens` | 256-1024 | Drives rollout cost linearly |
| `max_steps` | 500-2000 | Watch reward curve, not step count |
| Reward | rule-based first | Learned rewards are gameable |

## **Combining rewards**

```python
def combined_reward(completions, answer, **kwargs):
    """Correctness dominates; format compliance breaks ties."""
    correct = math_reward(completions, answer, **kwargs)
    formatted = [1.0 if "\\boxed{" in c else 0.0 for c in completions]
    return [c + 0.1 * f for c, f in zip(correct, formatted)]
```

Two rewards rather than one makes the trade-off explicit and prevents format-only shortcuts from paying off.