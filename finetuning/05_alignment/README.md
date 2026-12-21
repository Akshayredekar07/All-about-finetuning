# **Stage 05: Alignment and Post-Training**

*SFT shows what a good answer looks like. Preference tuning teaches which of two answers is better. RL learns from the model's own attempts, scored by a reward.*

**Full roadmap:** [`roadmap-nov2026/Stage 05 - Alignment and Post-Training.md`](../../roadmap-nov2026/Stage%2005%20-%20Alignment%20and%20Post-Training.md)

**Libraries:** `trl`, `peft`, `verl`, `OpenRLHF`, `SkyRL`

**Exit criterion:** one preference-optimized checkpoint and one RL checkpoint, each with a held-out win rate, a capability regression table and a written answer to "what went wrong".

---

## **Before You Start**

- [x] A trained SFT checkpoint (Qwen3 SQL LoRA from Project 1)
- [x] LoRA and QLoRA basics (Stage 04)
- [x] Chat templates and assistant-only loss
- [ ] A held-out prompt set that no training data touches
- [ ] A baseline regression table for the SFT checkpoint
- [ ] A way to judge answers: preference labels for DPO, a program that checks them for GRPO

---

## **Learning Order**

### **Step 1: Read the roadmap**

It holds the full curriculum: decision tables, math, code, labs and acceptance gates.

### **Step 2: Concept notes**

| Note | Roadmap section | Topic |
|---|---|---|
| `00-index.md` | | Scope map |
| `01-why-alignment.md` | §1, §3.1 | SFT, comparison and score signals on one example |
| `02-preference-optimization.md` | §3 | DPO, IPO, KTO, SimPO, ORPO, iterative DPO |
| `03-dpo-math.md` | §3.2 to 3.5 | Bradley-Terry, DPO loss, worked example, code |
| `04-grpo.md` | §4.2 to 4.7 | PPO against GRPO, group advantages, code |
| `05-reasoning-rl.md` | §4.8, §5, §6 | RLVR, DAPO, Dr.GRPO, GSPO, verifier design |
| `06-distillation.md` | §7 | Teacher and student, KL objective, calibration |
| `07-gradient-free.md` | §8 | QES and evolution strategies |
| `08-choosing-a-method.md` | §2, §4.9 | Decision tables |
| `09-pitfalls.md` | §13 | Known failure modes |
| `10-preflight-checklist.md` | §14, §15 | Pre-flight questions and acceptance gate |

### **Step 3: Build projects**

Costs are the roadmap's estimates, not measured runs.

| Order | Project | Folder | Lab | Cost |
|---|---|---|---|---|
| 1 | Preference data audit | `preference/` | Lab 2 | free |
| 2 | DPO on your SFT model | `preference/` | Lab 1 | about $5 to $15 |
| 3 | GRPO on a checkable task | `reasoning_rl/` | Lab 3 | about $10 to $25 |
| 4 | Reward hacking audit | `reasoning_rl/` | Lab 4 | free |
| 5 | Distillation | `distillation/` | Lab 5 | about $5 to $10 |

The audit comes first here: bad pairs waste the DPO run.

### **Step 4: Gradient-free (lowest priority)**

Read `notes/07-gradient-free.md`. Treat QES as an optional weekend experiment.

---

## **Decision Table**

| Situation | Method | Why |
|---|---|---|
| Format, style, instruction following | SFT (Stage 04) | demonstrations are enough |
| Clean preference pairs | **DPO** | the usual first choice |
| Noisy preference pairs | IPO | squared loss toward a fixed margin, less overfitting |
| Good or bad labels, no pairs | KTO | works on single labeled answers |
| Memory-bound | SimPO | no reference model |
| SFT and preference in one stage | ORPO | combined loss, no reference model |
| Fixed preference data used up | Iterative DPO | new pairs from the current model |
| A program can check the answer | **GRPO** | learns from its own attempts |
| Existing reward-model pipeline | PPO | works, but experimental in TRL |
| Reward hacking found | Fix the verifier or reward, limit drift with a KL penalty | the score no longer measures the task |
| Same behavior, smaller model | Distillation | compression, not alignment |

---

## **TRL Trainer Status (checked 21 December 2026)**

| Stable (`from trl import ...`) | Experimental (`trl.experimental`) |
|---|---|
| `SFTTrainer`, `DPOTrainer`, `KTOTrainer` | `ORPOTrainer`, `CPOTrainer` |
| `RewardTrainer`, `RLOOTrainer` | `PPOTrainer` |
| `GRPOTrainer`, `AsyncGRPOTrainer` | `GKDTrainer`, `OnlineDPOTrainer` |
| `DistillationTrainer` | `SDPOTrainer` and other newer methods |

`PPOTrainer` was **moved**, not removed: import it from `trl.experimental.ppo`. Experimental APIs can change in any release, so pin your TRL version before a long run.

References: https://github.com/huggingface/trl/blob/main/docs/source/index.md and https://huggingface.co/blog/trl-v1

---

## **Default Pipeline**

```
1. SFT (LoRA or QLoRA)                          Stage 04, done
2. DPO or GRPO on top of the SFT checkpoint     Stage 05, here
3. Optional: iterative DPO
4. Merge, quantize, serve                       Stage 10
```

Start RL from an SFT checkpoint on this hardware and budget. It is a practical rule, not a law: DeepSeek-R1-Zero ran RL directly on a base model.

---

## **Folder Structure**

```
05_alignment/
  README.md          this file
  notes/             concept notes 00 to 10
  preference/        Labs 1 and 2
  reasoning_rl/      Labs 3 and 4
  distillation/      Lab 5
  gradient_free/     QES experiments
  labs/              notebooks
  configs/           training configs
  results/           experiment results
```

---

## **Key Papers**

| Method | Paper | arXiv |
|---|---|---|
| PPO | Schulman et al., 2017 | 1707.06347 |
| DPO | Rafailov et al., 2023 | 2305.18290 |
| KTO | Ethayarajh et al., 2024 | 2402.01306 |
| GRPO | Shao et al. (DeepSeekMath), 2024 | 2402.03300 |
| ORPO | Hong et al., 2024 | 2403.07691 |
| SimPO | Meng et al., 2024 | 2405.14734 |
| DeepSeek-R1 | DeepSeek-AI, 2025 | 2501.12948 |
