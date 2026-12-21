# **08 — Choosing a Method**

## **Start with your data, not the method**

The method picks itself once you know what signal you have.

## **Decision table** (roadmap §2)

| Your situation | Method | Why |
|---|---|---|
| "I need format, style, instruction-following" | SFT (Stage 04) | Imitation is enough |
| "I have clean preference pairs" | **DPO** | The default alignment move |
| "My preference pairs are noisy" | IPO | MSE loss bounds the margin |
| "I have thumbs-up/down logs, no pairs" | KTO | Works on binary labels |
| "I'm memory-bound, can't fit a reference model" | SimPO | Half the memory |
| "I want SFT + preference in one stage" | ORPO | Combined loss |
| "My static preference data is saturated" | Iterative DPO | Re-label with current policy |
| "I have a programmatic verifier (math, code, SQL)" | **GRPO / RLVR** | Learns from its own attempts |
| "I have a legacy RLHF pipeline" | PPO | Works, but use verl/OpenRLHF (TRL removed it) |
| "The model is gaming the reward" | Rule-based RLVR + KL constraint | Learned rewards are gameable |
| "I need a smaller model at same quality" | Distillation | Compression, not new behavior |

## **By data shape**

```
Do you have preference pairs (chosen vs rejected)?
  YES → Clean? → DPO
  YES → Noisy? → IPO
  YES → Memory-bound? → SimPO
  YES → Want single stage? → ORPO
  NO → Do you have binary good/bad labels? → KTO
  NO → Do you have a programmatic verifier? → GRPO/RLVR
  NO → Do you have a big teacher model? → Distillation
  NO → None of the above? → Collect data first, then come back
```

## **By GPU budget**

| GPU | Methods that fit |
|---|---|
| 16 GB (T4) | SFT (QLoRA), SimPO, ORPO, Distillation |
| 24 GB (A10G, L4) | + DPO, KTO (small models) |
| 48 GB (L40S) | + DPO, KTO (7B models), GRPO (small G) |
| 80 GB (A100) | + GRPO (7B, G=8), full DPO |
| 141 GB (H200) | + GRPO (30B+), large G, long CoT |

## **By goal**

| Goal | Method |
|---|---|
| "Make the model follow a format" | SFT |
| "Make the model prefer concise answers" | DPO |
| "Make the model better at math" | GRPO with math verifier |
| "Make the model better at SQL" | GRPO with SQL execution verifier |
| "Make a 0.6B model as good as a 4B" | Distillation |
| "Align with human preferences at scale" | DPO (or KTO for binary feedback) |
| "Teach multi-step reasoning" | GRPO with process reward |