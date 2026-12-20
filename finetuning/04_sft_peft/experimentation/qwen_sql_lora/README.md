---
library_name: transformers
base_model: Qwen/Qwen3-0.6B
base_model_relation: merge
datasets:
  - xlangai/spider
language:
  - en
license: apache-2.0
pipeline_tag: text-generation
tags:
  - text-to-sql
  - sql
  - qwen3
  - lora
  - supervised-fine-tuning
  - spider
---

# **Qwen3-0.6B SQL SFT with LoRA**

*Text-to-SQL on Spider — supervised fine-tuning of Qwen3-0.6B, +20.5pp execution accuracy (37% → 57.5%)*

![Python](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Base](https://img.shields.io/badge/Base-Qwen3--0.6B-6A1B9A?style=flat-square)
![Method](https://img.shields.io/badge/Method-LoRA%20SFT-FFB300?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-Spider-14866D?style=flat-square)

This project adapts [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) for text-to-SQL using supervised fine-tuning and LoRA. Given SQLite table definitions and a question, it generates SQL. Training updates a small adapter while the base stays frozen; the released full checkpoint merges those learned changes into the base weights.

**Public model:** [akshayredekar77/qwen3-0.6b-sql-sft-lora](https://huggingface.co/akshayredekar77/qwen3-0.6b-sql-sft-lora). The public repository contains approximately 2.38 GB of FP32 model weights, tokenizer, configuration, license, and release provenance. Anyone can download the model; authentication is not required for public access. Load it directly with Transformers; separate adapter attachment is not required. The source run and its original adapter remain unchanged.

**Measured result:** training on 3,000 Spider examples raised quick execution accuracy from **37.0% to 57.5%** on the same 600 dev questions: **+20.5 percentage points** (55.4% relative), paired McNemar p = 3.69 × 10⁻²². This is a project-level execution comparison, not an official Spider test-suite score.

The 600-question score was measured using the original BF16 adapter runtime. The merged FP32 release passed two before/after logit checks, saved-model reload checks, and a generation smoke test; it has not been separately evaluated on all 600 questions.

[Base model](https://huggingface.co/Qwen/Qwen3-0.6B) · [Dataset](https://huggingface.co/datasets/xlangai/spider) · [Code and docs](https://github.com/Akshayredekar07/All-about-finetuning) · [Interactive write-up](https://huggingface.co/spaces/akshayredekar77/qwen3-sql-sft)

---

## **Model Overview**

| Property | Details |
|---|---|
| Task | Generate SQL from a database schema and an English question |
| Base model | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (thinking mode disabled) |
| Adaptation | Supervised fine-tuning with LoRA |
| Training data | 3,000 examples from [Spider](https://huggingface.co/datasets/xlangai/spider) (seed 42) |
| SQL dialect | SQLite |
| Hardware | Single NVIDIA L4 GPU on Hugging Face Jobs, 34.5 minutes |
| Artifact | Full merged Transformers checkpoint, approximately 2.38 GB FP32; original 40 MB adapter retained in the run archive |
| Intended use | Text-to-SQL experiments, learning, and research prototypes |

---

## **Quick Start**

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
model_id = "akshayredekar77/qwen3-0.6b-sql-sft-lora"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

schema = "CREATE TABLE employees (id INTEGER, name TEXT, department TEXT);"
question = "How many employees work in Sales?"
prompt = f"Schema:\n{schema}\n\nQuestion: {question}\n\nReturn only the SQL query."

messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,  # thinking mode is disabled for this task
)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=256, do_sample=False)  # greedy, as in evaluation
sql = tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
print(sql)
# Illustrative target: SELECT COUNT(*) FROM employees WHERE department = 'Sales';
```

The adapter was trained on one fixed prompt format, so inference must use the same one. See [Prompt Format](#prompt-format).

---

## **Prompt Format**

The exact prompt used in training and evaluation:

```text
Schema:
CREATE TABLE employees (id INTEGER, name TEXT, department TEXT);
CREATE TABLE departments (id INTEGER, name TEXT, budget REAL);

Question: How many employees work in Sales?

Return only the SQL query.
```

Expected output (SQL only, no explanation):

```sql
SELECT COUNT(*) FROM employees WHERE department = 'Sales';
```

Key details:
- Schema block contains all `CREATE TABLE` statements for the database, separated by newlines
- Question is a natural-language English question
- Instruction `Return only the SQL query.` is always appended
- Chat template uses `enable_thinking=False` (no `<think>` block)
- Generation is greedy (`do_sample=False`) with `max_new_tokens=256`

---

## **Results**

The latest experiment trained on **3,000 examples** and evaluated the base model (zero-shot) and the adapter on the **same 600 dev questions across all 20 dev databases**. The 3-shot baseline was skipped for this run.

| Model | Correct | Quick execution accuracy | Valid SQL |
|---|---|---|---|
| Qwen3-0.6B, zero-shot | 222 / 600 | 37.0% | 71.0% |
| Qwen3-0.6B + SQL LoRA (3k) | **345 / 600** | **57.5%** | **81.0%** |

The adapter answered 123 more questions correctly. Wilson 95% intervals are 33.2–40.9% for the base model and 53.5–61.4% for the adapter. In the paired comparison, 149 base failures became correct and 26 base successes became incorrect (McNemar p = 3.69 × 10⁻²²; the console's p = 0.0000 is rounding).

### **1k vs 3k training examples**

An earlier 1,000-example adapter scored 51% on a different 200-question subset. All of those 200 questions also appear in the 600-question set, so the two adapters can be compared on exactly the same questions:

| Model | Correct on the same 200 questions | Accuracy |
|---|---|---|
| Base zero-shot | 78 / 200 | 39.0% |
| Adapter, 1,000 training examples | 102 / 200 | 51.0% |
| Adapter, 3,000 training examples | **122 / 200** | **61.0%** |

On this matched subset the 3k adapter gains 10 points over the 1k adapter (19.6% relative): it fixed 26 earlier failures and regressed on 6 earlier successes (McNemar p = 0.000535). Base predictions were identical across both runs. This is a retrospective shared-dev comparison, not an untouched test benchmark.

The 1k run also tested a 3-shot base prompt: 62 / 200 (31%). That result is specific to its prompt and example choice and does not show that few-shot prompting generally lowers accuracy.

Public release evidence: [evaluation summary](https://huggingface.co/akshayredekar77/qwen3-0.6b-sql-sft-lora/blob/main/adapter_eval_summary.json) · [training summary](https://huggingface.co/akshayredekar77/qwen3-0.6b-sql-sft-lora/blob/main/training_summary.json) · [release provenance](https://huggingface.co/akshayredekar77/qwen3-0.6b-sql-sft-lora/blob/main/merge_provenance.json).

The historical per-question run archive remains private. The public model repository includes the measured 600-question evaluation summary and training/release metadata.

---

## **Training Details**

| Setting | Value |
|---|---|
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Adapter targets | All linear layers selected by PEFT |
| Epochs | 2 |
| Learning rate | 0.0002 |
| Scheduler / warmup ratio | Cosine / 0.05 |
| Batch size / gradient accumulation | 1 / 16 |
| Maximum sequence length | 4,096 tokens |
| Precision | BF16 on NVIDIA L4 |
| Memory strategy | Gradient checkpointing; no 4-bit quantization |
| Loss | SQL completion tokens only |
| Seed | 42 |

The 3,000-example run took **34.52 minutes**, peaked at **5.58 GB** allocated GPU memory, and finished with **0.3205 validation loss**. The 1,000-example run took 10.18 minutes and 5.54 GB. Durations exclude data preparation, evaluation, and uploads. Validation losses use different dev subsets and are not directly comparable. Validation loss measures token-level prediction quality, while execution accuracy measures whether the generated SQL returns matching results.

Training uses PyTorch, Transformers, TRL, and PEFT. Before training, the workflow checks answer masking and sequence lengths. The adapter is saved before evaluation, and artifacts are uploaded with each run.

**Framework versions:** PyTorch 2.8.0+cu128 · Transformers 4.56.2 · TRL 0.23.1 · PEFT 0.17.1 · Datasets 4.1.1 · Base model revision `c1899de289a04d12100db370d81485cdf75e47ca`

---

## **Evaluation**

The base model and the adapter receive identical questions. Zero-shot uses the schema and question with no examples. The adapter uses the same prompt format as zero-shot. Generation is greedy with a 256-new-token limit.

The evaluator checks whether SQLite accepts the query and whether its results match the reference query. It reports accuracy, Wilson confidence intervals, paired McNemar comparisons, and execution errors. Each query has a five-second limit and a 10,000-row result limit. Failures count as incorrect.

**The reported metric is quick execution accuracy. Official [Spider test-suite evaluation](https://github.com/taoyds/test-suite-sql-eval) is a separate step and has not been run.** The quick comparison ignores result ordering and duplicate rows, and a wrong query can return matching results by coincidence on one database.

---

## **Dataset**

[Spider](https://yale-lily.github.io/spider) is a cross-domain text-to-SQL benchmark with a predefined training split and a dev split. This project fine-tunes on training examples and evaluates on dev examples.

| Resource | Role |
|---|---|
| [Spider question/SQL pairs](https://huggingface.co/datasets/xlangai/spider) | Questions, reference SQL, database identifiers |
| [Spider SQLite databases](https://huggingface.co/datasets/HAL-9001/spider-databases) | Schema extraction and query execution |

Schemas are reconstructed from SQLite table definitions. Training examples are shuffled before selection, and dev subsets are sampled with a fixed seed. The full dev split has 1,034 examples. The project uses Spider's existing split and does no extra deduplication.

---

## **Limitations**

- Generated SQL can contain wrong joins, missing filters, invalid column names, or valid queries that answer the wrong question. Review outputs before running them against real data.
- Results come from a 600-question dev subset that was also used for validation-loss monitoring. The 200-question matched comparison is retrospective. Neither is an untouched test set.
- Prompt choice, evaluation subset, generation limits, and SQL execution limits all affect scores. Keep them fixed for controlled comparisons.
- Official full-dev test-suite accuracy, difficulty breakdowns, general-capability retention, and production reliability have not been measured.
- The preparation script downloads upstream data at default revisions, so data versions are not fully pinned.

---

## **Reproducing and Studying the Code**

This Hugging Face repository includes the complete project alongside the full model weights: training and evaluation source, cloud-job tooling, [requirements.txt](requirements.txt), and [PROJECT.md](PROJECT.md). The project guide covers dependency installation, local and HF Jobs execution, live evaluation, and full-model publishing. The [GitHub source](https://github.com/Akshayredekar07/All-about-finetuning) is under `finetuning/04_sft_peft/experimentation/qwen_sql_lora/`.

Suggested reading order: data preparation (`prep_data.py`) → training (`train_lora.py`) → evaluation (`eval_baseline.py`) → cloud runner (`hf_job.py`).

---

## **License and Attribution**

The full model is released under Apache-2.0, with the upstream Qwen license included. The [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B) lists Apache-2.0. The [Spider dataset](https://huggingface.co/datasets/xlangai/spider) and its [SQLite mirror](https://huggingface.co/datasets/HAL-9001/spider-databases) list CC BY-SA 4.0. Preserve upstream notices and dataset attribution when distributing artifacts. No Spider data is redistributed in the full model repository.

---

## **Citation**

```bibtex
@inproceedings{yu-etal-2018-spider,
    title = "{S}pider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-{SQL} Task",
    author = "Yu, Tao and Zhang, Rui and Yang, Kai and Yasunaga, Michihiro and Wang, Dongxu and Li, Zifan and Ma, James and Li, Irene and Yao, Qingning and Roman, Shanelle and Zhang, Zilin and Radev, Dragomir",
    booktitle = "Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing",
    year = "2018",
    address = "Brussels, Belgium",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/D18-1425",
    doi = "10.18653/v1/D18-1425",
    pages = "3911--3921"
}
```

---

## **Author**

Akshay Redekar · [Hugging Face](https://huggingface.co/akshayredekar77) · [GitHub](https://github.com/Akshayredekar07)
