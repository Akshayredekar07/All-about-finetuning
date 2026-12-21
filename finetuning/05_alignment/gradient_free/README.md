# **Gradient-Free Fine-Tuning**

QES (Quantized Evolution Strategies) — fine-tune without backpropagation.

**Notes:** `../notes/07-gradient-free.md`
**Roadmap:** §8

## **What's here**

Empty for now. This is the lowest-priority area — read the notes first, then decide if a weekend QES experiment is worth it.

## **When to come here**

- You want to fine-tune a quantized model (NF4/INT4) without a backward pass
- You're curious about evolution strategies for LLM optimization
- You have a verifiable reward and limited GPU memory

## **Key idea**

Sample parameter perturbations, evaluate each with inference + reward, estimate the gradient from the results. No backprop needed.