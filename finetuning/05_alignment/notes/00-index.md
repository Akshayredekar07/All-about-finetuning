# **00-index — Stage 05: Alignment and Post-Training**

Scope map. Full curriculum: [`roadmap-nov2026/Stage 05 - Alignment and Post-Training.md`](../../../roadmap-nov2026/Stage%2005%20-%20Alignment%20and%20Post-Training.md)

## **Notes**

| Note | Roadmap § | Topic | Project folder |
|---|---|---|---|
| `01-why-alignment.md` | §1, §3.1 | SFT vs preference vs RL, post-training pipeline | — |
| `02-preference-optimization.md` | §3 | DPO, IPO, KTO, SimPO, ORPO, iterative DPO | `preference/` |
| `03-dpo-math.md` | §3.2-3.5 | Bradley-Terry, DPO loss, worked example, code | `preference/` |
| `04-grpo.md` | §4.2-4.7 | PPO vs GRPO, group-relative advantages, code | `reasoning_rl/` |
| `05-reasoning-rl.md` | §4.8, §5, §6 | RLVR, DAPO/Dr.GRPO/GSPO, verifier design | `reasoning_rl/` |
| `06-distillation.md` | §7 | Teacher-student, KL objective, calibration | `distillation/` |
| `07-gradient-free.md` | §8 | QES, evolution strategies, no backprop | `gradient_free/` |
| `08-choosing-a-method.md` | §2, §4.9 | Decision tables | — |
| `09-pitfalls.md` | §13 | Known failure modes | — |
| `10-preflight-checklist.md` | §14-15 | Pre-flight questions, acceptance gate | — |

## **Build order**

```
Read roadmap → notes 01-08 → Lab 1 (DPO) → Lab 2 (data audit)
  → notes 04-05 → Lab 3 (GRPO) → Lab 4 (reward-hacking audit)
  → note 06 → Lab 5 (distillation) → note 07 (gradient-free, reading only)
  → notes 09-10 (pitfalls + pre-flight)
```

## **Method quick reference**

| Method | Data | VRAM | TRL status |
|---|---|---|---|
| DPO | (prompt, chosen, rejected) | 2x SFT | Stable |
| IPO | (prompt, chosen, rejected) | 2x SFT | Experimental |
| KTO | (prompt, completion, desirable: bool) | 2x SFT | Stable |
| SimPO | (prompt, chosen, rejected) | 1x SFT | Experimental |
| ORPO | (prompt, chosen, rejected) | 1x SFT | Experimental |
| GRPO | prompts + reward function | 2-3x SFT | Stable |
| PPO | prompts + reward model | 4x SFT | Removed from TRL |
| Distillation | (prompt, teacher logits/outputs) | 1x SFT | Stable |