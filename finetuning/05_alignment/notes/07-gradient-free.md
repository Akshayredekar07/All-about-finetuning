# **07 — Gradient-Free Fine-Tuning**

## **The idea**

No backpropagation. Estimate the gradient by sampling parameter perturbations and measuring reward:

1. Sample perturbations `{ε_1, ..., ε_N}`
2. Evaluate each via inference + verifiable reward: `{r_1, ..., r_N}`
3. Estimate gradient: `∇ ≈ (1 / Nσ²) Σ ε_i · r_i`
4. Update: `θ ← θ + α∇`

## **Why it matters**

- **No backward pass needed** — works natively in quantized environments (NF4, INT4)
- **No gradient instability** through quantization
- **Makes estimator variance visible** in a way backprop never does

## **QES (Quantized Evolution Strategies)**

Fine-tunes directly in NF4/INT4. Reported as competitive with GRPO on mathematical reasoning. Emerging method — useful as a weekend project.

**Why it's interesting for learners:**
- Requires no backward pass
- Runs against the same verifiers as GRPO
- Makes the estimator's variance visible
- Works on hardware that can't handle full backprop

## **When to consider it**

| Situation | Gradient-free? |
|---|---|
| Normal SFT/DPO/GRPO on modern GPU | No — backprop is faster and more stable |
| Quantized model, no backprop support | Yes — QES works natively in NF4/INT4 |
| Very limited compute | Maybe — but variance is high, needs many samples |
| Research/learning project | Yes — great for understanding optimization |

## **Trade-offs**

| | Backprop (SFT/DPO/GRPO) | Gradient-free (QES) |
|---|---|---|
| Speed per step | Fast | Slow (N inference passes per step) |
| Memory | High (activations + gradients) | Low (inference only) |
| Quantized training | Difficult | Native |
| Variance | Low | High (needs large N) |
| Maturity | Production-ready | Emerging |