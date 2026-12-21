# **Preference Optimization Projects**

DPO, IPO, KTO, SimPO, ORPO — offline preference-based alignment.

**Notes:** `../notes/02-preference-optimization.md`, `../notes/03-dpo-math.md`
**Roadmap:** §3, Labs 1-2

## **Labs**

| Lab | What | Cost |
|---|---|---|
| Lab 1: DPO from Scratch | Implement DPO loss, verify against TRL, train on UltraFeedback, sweep beta | ~$5-15 |
| Lab 2: Pairwise Data Audit | Label 200 pairs as obvious/close, report hard-negative rate | free |

## **Project idea: DPO on Qwen3-SQL**

Take the Stage 04 Qwen3-SQL SFT model and align it with DPO:

1. Generate preference pairs: for each Spider question, sample 2 SQL queries from the SFT model
2. Label: the one that executes correctly = chosen, the one that fails = rejected
3. Train DPO with `DPOTrainer` + LoRA
4. Evaluate: held-out execution accuracy + capability regression table

**Data format:**
```json
{"prompt": "Find all users older than 30", "chosen": "SELECT * FROM users WHERE age > 30", "rejected": "SELECT * FROM user WHERE age > 30"}
```