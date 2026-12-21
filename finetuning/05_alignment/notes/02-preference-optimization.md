# **02 — Preference Optimization: DPO, IPO, KTO, SimPO, ORPO**

## **The core idea**

Instead of "imitate this perfect answer" (SFT), preference optimization says:

> "For this prompt, answer A is better than answer B. Make A more likely and B less likely."

This is a **relative** signal. The model doesn't need to know what a perfect answer looks like — it just needs to know which of two answers is better.

## **The DPO family, selected by data shape** (roadmap §3.8)

| Variant | Mechanism | Data shape | When it wins | TRL status |
|---|---|---|---|---|
| **DPO** | Direct preference loss vs reference model | `(prompt, chosen, rejected)` | Clean pairs. The default | Stable |
| **IPO** | Replaces sigmoid with MSE, bounding the margin | Noisy pairs where DPO overfits | Noisy preference data | Experimental |
| **KTO** | Kahneman-Tversky; no pairs required | `(prompt, completion, desirable: bool)` | Thumbs-up logs without A/B pairs | Stable |
| **SimPO** | Removes reference model; length-normalized log-prob with margin | Pairs, but memory-bound | Half the memory | Experimental |
| **ORPO** | SFT and preference losses combined in one stage | Pairs | Single-stage pipeline | Experimental |
| **Iterative DPO** | Generate fresh pairs with current policy, label, repeat | A reward model to label with | Static data saturated | Pattern, not a trainer |

## **Methods compared** (roadmap §3.9)

| Method | Year | Reference model | Reward model | Key idea |
|---|---|---|---|---|
| PPO (RLHF) | 2022 | Yes | Yes | Complex actor-critic |
| DPO | 2023 | Yes (frozen) | No | Direct from pairs |
| IPO | 2023 | Yes | No | Better on small/noisy data |
| KTO | 2024 | Yes | No | Binary feedback |
| SimPO | 2024 | **No** | No | Average log-probability reward |
| ORPO | 2024 | **No** | No | Single-stage SFT + alignment |

## **TRL trainer stability**

**Stable:** `SFTTrainer`, `DPOTrainer`, `KTOTrainer`, `RewardTrainer`, `RLOOTrainer`, `GRPOTrainer`, Distillation trainer

**Experimental** (imported from `trl.experimental`, can disappear in a minor release): `ORPOTrainer`, `CPOTrainer`, `IPOTrainer`, `GKDTrainer`

**Removed:** `PPOTrainer` — use verl or OpenRLHF for PPO.

**Pin versions before a long run.**

## **Data formats**

```json
// DPO / IPO / SimPO / ORPO — pairs
{"prompt": "...", "chosen": "...", "rejected": "..."}

// KTO — binary labels
{"prompt": "...", "completion": "...", "desirable": true}
{"prompt": "...", "completion": "...", "desirable": false}
```

## **Best practices**

- **Start with DPO.** Best documented, most examples, stable in TRL.
- **beta = 0.1 to 0.2** is the default range (KL penalty strength).
- **You need an SFT model first.** DPO refines; it doesn't replace SFT.
- **Mix ~80% SFT data with 20% preference data** during DPO to prevent forgetting.
- **Quality of pairs > quantity.** 500 high-quality pairs beat 5,000 noisy ones.
- **Hard-negative rate should be >20%.** If chosen is obviously better, the gradient is tiny.
- **LoRA works with DPO.** Use `peft_config` in `DPOConfig`. Reference model is the adapter-disabled base.