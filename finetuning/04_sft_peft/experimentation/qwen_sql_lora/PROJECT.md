# **Qwen3 SQL LoRA — Project Documentation**

Fine-tuning Qwen3-0.6B for text-to-SQL on Spider using LoRA SFT. Verified result: **+20.5 percentage points** execution accuracy (37% → 57.5%) on 600 dev questions with a 3,000-example adapter.

---

## **1. Results Summary**

### **Main experiment (3k adapter vs base, 600 questions, 20 databases)**

| Metric | Base zero-shot | 3k SFT adapter | Change |
|---|---|---|---|
| Quick execution accuracy | 222/600 (37.0%) | **345/600 (57.5%)** | **+20.5 pp** (55.4% relative) |
| Valid SQL | 426/600 (71.0%) | 486/600 (81.0%) | +10.0 pp |
| Accepted by SQL cleaner | 559/600 (93.17%) | 600/600 (100%) | +6.83 pp |
| Wilson 95% CI (exec acc) | 33.2–40.9% | 53.5–61.4% | — |
| Execution errors | 2 | 0 | −2 |

Paired McNemar: 149 fixes, 26 regressions → 123 net additional correct. p = 3.69×10⁻²².

### **Learning curve (same 200 shared questions)**

| Model | Correct | Accuracy | Wilson 95% CI |
|---|---|---|---|
| Base zero-shot | 78/200 | 39.0% | 32.5–45.9% |
| 1k adapter | 102/200 | 51.0% | 44.1–57.8% |
| 3k adapter | 122/200 | **61.0%** | 54.1–67.5% |

3k vs 1k on identical questions: +10 pp (19.6% relative), 26 fixes / 6 regressions, p = 0.000535.

**These are project quick-execution scores, not official Spider test-suite scores.**

---

## **2. Model & Training Configuration**

| Property | Value |
|---|---|
| Base model | `Qwen/Qwen3-0.6B` (revision `c1899de289a04d12100db370d81485cdf75e47ca`) |
| License | Apache 2.0 |
| Method | LoRA SFT via TRL `SFTTrainer` + PEFT |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | All linear layers |
| Epochs / LR / schedule | 2 / 2e-4 / cosine, warmup 0.05 |
| Batch / grad accum | 1 / 16 |
| Max sequence length | 4096 tokens |
| Precision | BF16 (no quantization) |
| Gradient checkpointing | Enabled |
| Loss | Completion-only (prompt tokens masked with -100) |
| Seed | 42 |
| Hardware | NVIDIA L4 (HF Jobs) |
| Peak VRAM | 5.58 GB |
| Training time (3k) | 34.52 min (376 optimizer steps) |
| Final val loss (3k) | 0.3205 |
| Adapter size | ~40 MB |

---

## **3. Dataset**

- **Source:** [xlangai/spider](https://huggingface.co/datasets/xlangai/spider) (CC BY-SA 4.0)
- **Schemas:** Rebuilt from [Spider SQLite mirror](https://huggingface.co/datasets/HAL-9001/spider-databases) via `sqlite_master`
- **Splits:** Existing Spider train/dev splits retained; no additional dedup or grouped splitting
- **Row format:** `{context: <schema>, question: <NL>, answer: <SQL>, db_id: <id>}`
- **1k run:** 1000 train / 200 dev (18 databases)
- **3k run:** 3000 train / 600 dev (all 20 databases)

---

## **4. Prompt Format**

```text
Schema:
CREATE TABLE employees (id INTEGER, name TEXT, department TEXT);

Question: How many employees work in Sales?

Return only the SQL query.
```

Uses Qwen chat template with `enable_thinking=False`. Loss on SQL completion + `<|im_end|>` only. Render check verifies exactly one end token and no `<think>` block in trained tokens.

---

## **5. Project Scope (what was done / cut)**

**Done:**
1. Spider (not synthetic) — train on train split, test on official dev split with real SQLite DBs
2. Baselines on same prompt + scorer — base zero-shot vs SFT (3-shot optional via `--skip_3shot`)
3. Statistics — Wilson 95% CIs + paired exact McNemar (in `eval_baseline.py`)
4. One ablation — training size learning curve: 1k / 3k
5. Complete HF model repository — full merged weights, source scripts, requirements, and README/PROJECT documentation

**Cut (do not do):** lm-eval regression, perplexity slice, HF buckets, thinking-mode baseline, Trackio, BIRD, Gradio demo, official test-suite scoring (follow-up).

---

## **6. Files**

| File | Role |
|---|---|
| `prep_data.py` | Spider → train/val JSONL (schemas from sqlite_master) |
| `train_lora.py` | TRL+PEFT training with mask checks and fail-fast truncation check |
| `eval_baseline.py` | Zero-shot / 3-shot / SFT eval, Wilson CI, McNemar, quick execution accuracy |
| `sql_metrics.py` | Supplementary legacy metric helpers; headline scoring is in eval_baseline.py |
| `publish_to_hf.py` | Merge the saved adapter with its exact base, validate, and publish a full model |
| `build_hf_job.py` | Bundle training jobs, or full-model publishing with `--publish-full` |
| `hf_job.py` | HF Jobs cloud pipeline (prepare → train → eval → upload) |
| `requirements.txt` | Pinned dependencies for the end-to-end project |
| `.gitignore` | Exclude local environments, secrets, datasets, caches, and generated outputs |
| `PROJECT.md` | Detailed workflow and reproducibility guide |
| `README.md` | Project landing page (HF-style model card) |
| `data/ results/ logs/ outputs/` | Gitignored artifacts |

---

## **7. Running the Pipeline**

### **Environment and dependencies**

This folder is self-contained and is included in the HF model repository alongside the weights. Use Python 3.11 or 3.12; verified cloud jobs use 3.12. The local `requirements.txt` contains only this experiment's tested stack, rather than every dependency in the larger learning repository.

For the existing monorepo, keep the shared environment at `D:\All-about-finetuning\venv`. From this project folder, install only if local training/inference dependencies are needed:

```powershell
uv pip install --python D:/All-about-finetuning/venv/Scripts/python.exe -r requirements.txt
```

These pins may change package versions in that shared environment. Cloud-only users can skip the heavy local install: install the HF CLI with `uv tool install huggingface_hub`, log in with `hf auth login`, and build the job using the existing shared Python interpreter. The job installs its own dependencies remotely.

For a standalone clone of the HF model repository, run these commands from the clone root. The virtual environment then belongs to the root of that standalone repository:

```powershell
uv venv --python 3.12 venv
uv pip install --python ./venv/Scripts/python.exe -r requirements.txt
.\venv\Scripts\Activate.ps1
```

On Linux use `venv/bin/python` and activate `venv/bin/activate`. Local training and evaluation require CUDA-enabled PyTorch and an NVIDIA GPU. Confirm CUDA availability before running them; the cloud command selects its own hardware. GPU software installation depends on the target machine. Pin versions are documented in requirements and the HF job metadata.

Cloud artifact commands default to the author's private run archive. Reproducing users must pass `--repo_id YOUR_USERNAME/qwen3-0.6b-sql-lora-runs` to their training/evaluation jobs and possess the appropriate HF Jobs and repository-write permissions. The saved release's private source archive needs access; fresh training downloads public Spider resources.

### **Local (requires CUDA GPU)**

```powershell
cd D:\All-about-finetuning\finetuning\04_sft_peft\experimentation\qwen_sql_lora

# Prepare data
python prep_data.py --db_dir ./spider_db --train 1000 --val 200

# Verify rendering and masking
python train_lora.py --render-only --bs 1 --grad_accum 16 --grad_ckpt

# Smoke test (20 steps)
python train_lora.py --smoke --bs 1 --grad_accum 16 --grad_ckpt --out_dir outputs/smoke

# Full training
python train_lora.py --bs 1 --grad_accum 16 --grad_ckpt

# Evaluate
python eval_baseline.py --all --adapter outputs/qwen3-0.6b-sql-lora/adapter
```

### **HF Jobs (cloud GPU, no local PyTorch needed)**

```powershell
# Build the job bundle
D:\All-about-finetuning\venv\Scripts\python.exe build_hf_job.py

# Smoke test (~$0.40 at $0.80/hr)
hf jobs uv run --flavor l4x1 --python 3.12 --timeout 30m --secrets HF_TOKEN outputs/hf_job.py --stage smoke --skip_3shot

# Full 3k run (~$1.60 for 2h budget)
hf jobs uv run --flavor l4x1 --python 3.12 --timeout 2h --secrets HF_TOKEN outputs/hf_job.py --stage full --train 3000 --val 600 --skip_3shot

# Download results
hf download akshayredekar77/qwen3-0.6b-sql-lora-runs --local-dir outputs/hf-runs
```

Artifacts saved to private repo: `akshayredekar77/qwen3-0.6b-sql-lora-runs` under `runs/<stage>-<job_id>/`.

---

## **8. Using the Released Full Model**

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "akshayredekar77/qwen3-0.6b-sql-lora-merged"
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
).eval()

schema = "CREATE TABLE employees (id INTEGER, name TEXT, department TEXT);"
question = "How many employees work in Sales?"
prompt = f"Schema:\n{schema}\n\nQuestion: {question}\n\nReturn only the SQL query."
text = tok.apply_chat_template(
    [{"role": "user", "content": prompt}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
inputs = tok(text, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False)
answer = tok.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(answer)
```

---

## **9. Publishing the Full Model**

The merged model has already been published. It loads directly with Transformers; the original adapter stays in the training run archive. There is one publisher, `publish_to_hf.py`, and one model card, `README.md`.

To prepare a future full-model release job from the current README:

```powershell
D:/All-about-finetuning/venv/Scripts/python.exe build_hf_job.py --publish-full
```

This writes `outputs/publish_to_hf.py`. Building starts no job. For a new release, choose a new target repository because the publisher deliberately refuses to overwrite an existing model repository:

```powershell
hf jobs uv run --flavor cpu-upgrade --python 3.12 --timeout 45m --secrets HF_TOKEN outputs/publish_to_hf.py --target_repo YOUR_USERNAME/NEW_MODEL_NAME
```

The command starts paid CPU compute. Default source arguments refer to the verified private 3k run and pin its immutable archive revision. To choose another source, use `--source_repo`, `--source_run`, and `--source_revision`; its measurements must match the card/verification expectations before publishing. The publisher merges in FP32, checks logits before and after merging, saves/reloads a complete checkpoint, runs a generation smoke check, preserves the upstream license, and uploads privately. It does not train again. Its source-run validation intentionally targets the measured 3k experiment.

### **What belongs in the complete model repository**

Keep the existing full model shards, index, configuration, tokenizer/chat template, license, evaluation/training summaries, provenance, and checksums. Alongside those model artifacts, include `README.md`, `PROJECT.md`, `requirements.txt`, `.gitignore`, and these source files: `prep_data.py`, `train_lora.py`, `eval_baseline.py`, `sql_metrics.py`, `hf_job.py`, `build_hf_job.py`, and `publish_to_hf.py`.

Exclude local `data`, `spider_db`, `outputs`, `results`, `logs`, virtual environments, caches, optimizer checkpoints, generated job bundles, and all credentials. Model weights at the repository root remain versioned; the ignore file excludes generated training directories rather than the published model files. README is the model landing page and PROJECT is this operational guide.

---

## **10. Limitations**

- Evaluation reuses dev data also monitored during training — not an untouched test set
- Quick execution compares unordered row sets; ignores row order and duplicates, can accept semantically different queries that return same rows
- 5-second SQL timeout, 10,000-row result limit; failures count as incorrect
- 600-question subset is not the full 1,034-example official dev set
- Official Spider test-suite scores and difficulty breakdowns not yet computed
- General-capability retention (forgetting) not evaluated
- Invalid joins, table-name errors, omitted filters remain (e.g., 17/67 on world_1, 18/57 on car_1)

---

## **11. Full Model Release and Run Artifacts**

The verified 3k adapter has been merged with its exact Qwen3-0.6B base revision and uploaded as a standalone Transformers checkpoint:

- **Full model:** [akshayredekar77/qwen3-0.6b-sql-lora-merged](https://huggingface.co/akshayredekar77/qwen3-0.6b-sql-lora-merged), currently private.
- **Release revision:** `34811934c4c1e357bf30d20c856e234d8a842bb8`.
- **Source:** `full-6b279780b24e6835cb5bdbde`, archive revision `2a1cc69a5636f2140d9cd81048442316555f1b8b`.
- **Packaging:** approximately 2.38 GB FP32 weights in three Safetensors shards, tokenizer/chat template, model/generation configuration, upstream license, training and adapter evaluation summaries, merge provenance, and SHA-256 checksums.
- **Validation:** two before/after merge logit checks and two saved-checkpoint reload checks passed at absolute/relative tolerance 0.0001. Maximum observed absolute logit difference was 0.00004912. A full-model generation smoke test returned `SELECT count(*) FROM employees`.
- **Release job:** [6b27ad521ba84414f2876239](https://huggingface.co/jobs/akshayredekar77/6b27ad521ba84414f2876239), completed on CPU; no training repeated.

The 57.5% benchmark describes the original BF16 adapter runtime. The merged FP32 checkpoint has the functional checks above, not a repeated 600-question benchmark. The original adapter archive remains intact. The full checkpoint loads directly with Transformers and requires no PEFT adapter attachment.

`publish_to_hf.py` is the sole full-model publisher. `build_hf_job.py --publish-full` bundles it with the single `README.md`. `PROJECT.md` is retained for detailed instructions; duplicate model cards and separate release helpers have been removed.

### **Original run archive**

| Run | Link |
|---|---|
| 1k training | `runs/full-6b277db81ba84414f28742c9` |
| 1k eval recovery | `runs/eval-6b2786771ba84414f2874a2c` |
| 3k training + eval (selected) | `runs/full-6b279780b24e6835cb5bdbde` |

Repo: `https://huggingface.co/akshayredekar77/qwen3-0.6b-sql-lora-runs` (private)

---

## **12. Attribution**

- **Model:** [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) — Apache 2.0
- **Dataset:** [Spider](https://yale-lily.github.io/spider) — CC BY-SA 4.0
- **Paper:** Tao Yu et al., *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*, EMNLP 2018
