# 00 - Run plan: qwen_sql_lora (Qwen/Qwen3-0.6B, text-to-SQL, LoRA)

Goal: fine-tune Qwen/Qwen3-0.6B with LoRA to generate SQL from natural language, measured by exact-match + execution accuracy on a held-out set.

## Steps

1. **Environment** - `venv` at repo root (`uv venv --python 3.12 venv`, `uv pip install -r requirements.txt` + `python-dotenv`); `hf auth whoami` with the write token. Commands: `documents/hf-cli-commands.md`.
2. **Data** - run `prep_data.py`: downloads a Hub text-to-SQL dataset (default `b-mc2/sql-create-context`) and writes a SUBSET (default 1000 train / 200 val; whole dataset not needed) to `data/train.jsonl` / `data/val.jsonl` with keys `context`, `question`, `answer`.
3. **Render/mask check (gate)** - `python train_lora.py --render-only` -> `logs/render_check.txt`. Trained-on decode must be exactly the SQL + `<|im_end|>`, count of `<|im_end|>` == 1, no `<think>` (note 01 section 6.7).
4. **Smoke run (gate)** - `python train_lora.py --smoke` (64 rows, 20 steps) on the HF cloud GPU Space. Check eval loss is sane and `run_summary.json` peak VRAM fits.
5. **Full run** - `python train_lora.py` (2 epochs, lr 2e-4, r=16, alpha=32, max_length 512). Adapter -> `outputs/qwen3-0.6b-sql-lora/adapter`, summary -> `outputs/.../run_summary.json`.
6. **Metrics** - write `sql_metrics.py` (exact match + execution accuracy on sqlite), run base model vs adapter on `data/val.jsonl`, save table to `results/`.
7. **Publish** - `push_to_hub` the adapter (write token), mirror checkpoints to a HF bucket, full write-up in `01_qwen3-0.6b_sft_detailed.md`.

## Files

| file | role |
|---|---|
| `00_run_plan.md` | this plan |
| `01_qwen3-0.6b_sft_detailed.md` | full write-up: config, hyperparams, metrics, samples |
| `prep_data.py` | builds `data/train.jsonl` + `data/val.jsonl` from a Hub dataset (subset) |
| `train_lora.py` | training script (TRL SFTTrainer + PEFT), done - review passed |
| `sql_metrics.py` | exact-match + execution-accuracy eval - TO WRITE |
| `data/ results/ logs/ outputs/` | artifacts |

## Notes from reviewing train_lora.py

- Data contract: `data/train.jsonl` / `data/val.jsonl`, keys `context`, `question`, `answer`.
- Prompt-completion format + `completion_only_loss=True`; completion gets `<|im_end|>` appended, so the stop token is trained (note 01 section 6.7).
- `enable_thinking=False` in the chat template matches inference-time rendering.
- bf16 only when compute capability >= 8 (T4 falls back to fp16); `model_init_kwargs={"dtype": ...}` and `eval_strategy` are the transformers v5 names - consistent with pinned `transformers==5.24.1`.
- Requires CUDA (`assert torch.cuda.is_available()`) -> run on the HF cloud GPU, not locally.
- `uv run` would try to create a project env; with the venv activated, plain `python train_lora.py ...` is right.
