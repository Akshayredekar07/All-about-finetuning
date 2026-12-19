# 00-index — Stage 04: SFT and PEFT

Scope map: which note covers SFT, which covers PEFT (LoRA/QLoRA), and which lab runs what.

## SFT (supervised fine-tuning)

| Note | Topic | Lab |
|---|---|---|
| `01-sft-in-the-stack.md` | What SFT does, where it sits, the loss (shift, mask, `-100`) | `labs/01_lora_from_scratch.ipynb` (loss mechanics, CPU) |
| `07-sft-trainer.md` | TRL `SFTTrainer`, data formats, flags | `labs/04_qlora_sft_run.ipynb` (real run, GPU) |
| `08-optimizers-schedules.md` | Optimizer, LR schedule, gradient accumulation | `labs/04_qlora_sft_run.ipynb`, `labs/05_lora_sweep.ipynb` |
| `09-thinking-mode.md` | Thinking/reasoning traces in SFT data | `labs/06_thinking_mix.ipynb` |
| `10-forgetting.md` | Catastrophic forgetting and regression eval | `labs/07_forgetting_eval.ipynb` |
| `13-debugging-and-eval.md` | Reading loss curves, held-out outputs | `labs/04_qlora_sft_run.ipynb` |
| `14-preflight-answers.md` | Pre-flight checklist answers | — |

## PEFT (parameter-efficient fine-tuning: LoRA / QLoRA)

| Note | Topic | Lab |
|---|---|---|
| `02-lora-math.md` | LoRA math: rank, alpha, scaling, what changes | `labs/01_lora_from_scratch.ipynb`, `labs/lora.py` |
| `03-lora-config.md` | LoRA config: target modules, r, alpha, dropout, bias | `labs/05_lora_sweep.ipynb` |
| `04-lora-family.md` | LoRA variants (DoRA, rsLoRA, PiSSA, ...) | `labs/05_lora_sweep.ipynb` |
| `05-memory-budget.md` | VRAM math: full FT vs LoRA vs QLoRA | `labs/02_vram_calculator.ipynb` |
| `06-qlora.md` | QLoRA: 4-bit NF4, double quantization, paged optimizers | `labs/03_qlora_loading.ipynb`, `labs/04_qlora_sft_run.ipynb` |
| `11-checkpoints.md` | Saving, merging, resuming adapters | `labs/08_merge_save_resume.ipynb` |
| `12-accelerate.md` | Multi-GPU / DeepSpeed launch | — |

## Pipeline order

`02_vram_calculator` (pick a method your GPU can afford) → `03_qlora_loading` (load + measure) → `04_qlora_sft_run` (train) → `05_lora_sweep` (tune r/alpha) → `07_forgetting_eval` (regression check) → `08_merge_save_resume` (ship the adapter).
