# **09 — Pitfalls**

Known failure modes from the roadmap (§13). Read before every alignment run.

## **DPO pitfalls**

| Pitfall | Symptom | Fix |
|---|---|---|
| **Easy pairs teach nothing** | Reward margin barely moves | Audit hard-negative rate — should be >20%. Regenerate pairs if too easy. |
| **beta matters more than LR** | Model barely changes or destroys SFT | beta sets KL strength. 0.1-0.2 is the default range. |
| **DPO overfits noisy pairs** | Training loss drops but eval win rate drops | Switch to IPO (bounded margin) |
| **Forgetting SFT knowledge** | Capability regression on held-out tasks | Mix ~80% SFT data with 20% preference data during DPO |

## **GRPO pitfalls**

| Pitfall | Symptom | Fix |
|---|---|---|
| **No KL term → drift** | Model diverges from reference, produces garbage | Keep `beta` on (0.04 default), watch KL curve |
| **Length inflation** | Completion length rises monotonically | Add Dr.GRPO or a length penalty |
| **Zero group variance** | No gradient — all rollouts score the same | Usually a formatting bug in the verifier. Check reward distribution per group. |
| **Reward hacking** | Reward rises, variance collapses, length explodes | Switch to rule-based RLVR, hold out verifier variant, audit trajectories |
| **Sparse rewards** | Most groups have all-zero rewards | Use partial credit (e.g., fraction of tests passed, not binary pass/fail) |

## **General pitfalls**

| Pitfall | Fix |
|---|---|
| **PPO not in TRL** | `from trl import PPOTrainer` fails. Use verl or OpenRLHF. |
| **Experimental trainers disappear** | IPO, ORPO, CPO live in `trl.experimental`. Pin versions. |
| **Distillation changes calibration** | Re-evaluate confidence thresholds after distilling |
| **No SFT base** | No RL works without a seeded SFT checkpoint. Do Stage 04 first. |
| **Format compliance drops** | Cheapest hacking signal. Check every eval. Target: ≥95% after GRPO. |