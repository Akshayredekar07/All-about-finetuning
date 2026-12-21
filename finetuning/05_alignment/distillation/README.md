# **Distillation Projects**

Teacher-student training — compress a large model into a small one.

**Notes:** `../notes/06-distillation.md`
**Roadmap:** §7, Lab 5

## **Lab 5: Distillation**

- Distill a larger model into a 4B student on domain data
- Compare student accuracy vs teacher on same held-out set
- Quantize the student, compare accuracy delta vs teacher's quantized delta

## **Project idea: Distill Qwen3-4B into Qwen3-0.6B for SQL**

1. Teacher: Qwen3-4B (or your 30B Glimmer when ready)
2. Student: Qwen3-0.6B
3. Data: Spider questions + teacher's SQL outputs (response distillation) or teacher's reasoning traces (reasoning distillation)
4. Train with KL divergence loss
5. Evaluate: student vs teacher on held-out Spider dev set
6. Quantize student, measure accuracy delta

**Cost:** ~$5-10 (teacher inference + small model training)