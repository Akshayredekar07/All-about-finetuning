# **06 — Distillation**

## **What it is**

Distillation trains a small model (student) to mimic a large model (teacher). The student learns from the teacher's output distributions, not just its final answers.

**Use it when:** you need a smaller, faster, cheaper model of similar quality, or you cannot serve the teacher (cost, latency, licensing).

**Do NOT use it for:** teaching new behavior. Distillation is compression, not new capability.

## **The objective**

$$L = \alpha \cdot \text{KL}(p_{\text{student}} \,\|\, p_{\text{teacher}}) + (1 - \alpha) \cdot \text{CE}(y, p_{\text{student}})$$

```python
import torch
import torch.nn.functional as F

def distillation_loss(student_logits, teacher_logits, labels, alpha=0.5, temperature=1.0):
    s = F.log_softmax(student_logits / temperature, dim=-1)
    t = F.softmax(teacher_logits / temperature, dim=-1)
    kl = F.kl_div(s, t, reduction="batchmean") * (temperature ** 2)
    ce = F.cross_entropy(student_logits, labels)
    return alpha * kl + (1 - alpha) * ce
```

- `alpha` weights the KL term (teacher mimicry) against cross-entropy (ground truth)
- `temperature` softens the distributions — higher temperature reveals more about the teacher's uncertainty

## **Response vs reasoning distillation**

| Type | What the student learns | Data needed |
|---|---|---|
| **Response** | Teacher's final answers | (prompt, teacher_completion) |
| **Reasoning** | Teacher's chain-of-thought | (prompt, teacher_reasoning + answer) |

Reasoning distillation (e.g., DeepSeek-R1-Distill) captures the teacher's step-by-step decomposition. The student internalizes systematic problem-solving, not just surface-level outputs.

**Distilling Step-by-Step** (Hsieh et al., 2023): a 770M T5 model outperformed 540B PaLM using only 80% of the data, by training on labels + rationales.

## **When distillation beats SFT on teacher outputs**

It usually doesn't. SFT on teacher outputs (response distillation) discards the information in the logit distribution — the teacher's uncertainty, its second-choice tokens, its calibration. Full KL distillation preserves this.

## **Caveats**

- **Calibration loss:** distilled models are typically less calibrated than the teacher. A student matching teacher accuracy can still be worse on confidence calibration.
- **Different quantization thresholds:** distilled models often have different optimal quantization thresholds than the teacher. Re-evaluate after quantizing.
- **Always re-evaluate** on your actual workload, not just benchmark accuracy.

## **Tools**

| Tool | Use |
|---|---|
| `transformers` + custom loop | Full KL distillation |
| TRL `DistillationTrainer` | Stable, maintained |
| `accelerate` | Multi-GPU distillation |
| TextBrewer | Task-specific distillation framework |
| `distilabel` | Synthetic data generation from teacher APIs |
| DeepSeek-R1-Distill | Reference implementation for reasoning distillation |

## **TRL Distillation trainer**

```python
from trl import DistillationConfig, DistillationTrainer

trainer = DistillationTrainer(
    model="Qwen/Qwen3-0.6B",              # student
    teacher_model="Qwen/Qwen3-4B",         # teacher
    args=DistillationConfig(
        output_dir="./distilled-model",
        alpha=0.5,
        temperature=2.0,
        learning_rate=1e-4,
    ),
    train_dataset=dataset,
)
trainer.train()
```