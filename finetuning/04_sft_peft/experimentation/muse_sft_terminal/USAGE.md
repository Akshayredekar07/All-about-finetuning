See `CPU_TEST_STEPS.md` for the full command log and manual CPU-only runbook.

# Muse Glimmer terminal SFT

Run every command from this project directory. Configuration is read from
`configs/train_config.yaml`, bundled into the HF scripts, and saved with run artifacts.

## Local CPU check (no training dataset download)

The local check downloads no model assets or training dataset. It uses synthetic
trajectories, an in-memory tokenizer, and a tiny randomly initialized GPT-2 model for one CPU optimizer step.
It checks syntax, statistics, tokenizer masks, TRL/PEFT/collator interoperability,
short commands, length rejection, leakage failures, and evaluation routing/parsing.
It does not load the pretrained 30B model or use CUDA.

PowerShell, after the CPU environment has been installed:

```powershell
.\.venv-cpu\Scripts\python.exe src/cpu_check.py
.\.venv-cpu\Scripts\python.exe src/build_hf_job.py
```

## HF CPU-only preflight

The generated `outputs/cpu_job.py` uses CPU-only PyTorch and refuses CUDA.
The remote check additionally prepares 4 train + 2 validation examples from a
streaming scan capped at 2,000 rows, downloads pinned benchmark instructions,
runs benchmark/train/validation overlap gates, and renders assistant masks.
Parquet streaming can fetch a complete row group/shard, so a small row count
is not a strict network-byte limit. This dataset access happens remotely only.
No 30B model weights are requested. The bundle also contains the GPU scripts,
but the CPU stage never executes GPU training.

```powershell
hf auth whoami
hf jobs uv run --flavor cpu-basic --python 3.12 --timeout 1h --secrets HF_TOKEN outputs/cpu_job.py --stage cpu
hf jobs logs JOB_ID
hf jobs inspect JOB_ID
```

The shell must have `HF_TOKEN` set, with Jobs access and write access to the private
run archive `akshayredekar77/muse-glimmer-terminal-sft-runs`. Do not paste tokens
into commands or commit them. The runner uploads data manifests, logs, and
`logs/cpu_report.json` under `runs/cpu-JOB_ID/`. Read `job_status.json` as well as
the HF exit status. A timeout can kill the process before its final upload.

## Future GPU commands — only after CPU validation and separate authorization

```powershell
hf jobs uv run --flavor a100-large --python 3.12 --timeout 1h --secrets HF_TOKEN outputs/hf_job.py --stage smoke
hf jobs uv run --flavor h200 --python 3.12 --timeout 8h --secrets HF_TOKEN outputs/hf_job.py --stage full --train 5000 --val 500
```

CPU success cannot validate 30B weight loading, CUDA/bitsandbytes compatibility,
GPU memory requirements, or training quality. A GPU smoke test remains necessary.
GPU jobs only train; evaluation runs separately on a Docker host with an inference
server. Adapters, configuration, summaries and logs are archived privately.

## Data policy and reproducibility

- Pin checkpoint, dataset subset/revision, and benchmark git revision in the YAML.
- Benchmark: Terminal-Bench 2.0 source task instructions at the configured commit.
  This replaces the old unverified 4.1/latest references. For other benchmarks,
  prepare the exact instruction manifest and supply `prep_data.py --eval_tasks`.
- The released corpus schema has no per-row success field. `success_policy: curated`
  accepts unknown success, rejects explicit failures, and records counts; it does
  **not** mean independently verified task success. Set `strict` to require a
  positive per-row signal, using a source that actually supplies one.
- No silent fallback dataset, no first-row dataset rejection, no truncation.
- Stop after enough examples or fail at `scan_limit`. Split by task hash, retain
  one trajectory per task, and remove near overlaps across splits and benchmark.
- Preserve short shell commands and source system prompts. Reject unsupported
  structured tool-call schemas instead of silently converting them to text.
- Save revision metadata and SHA-256 hashes with the prepared data.

## Evaluation (separate Docker host)

Install a Harbor/vLLM version supporting this model and validate their runtime
before a full evaluation. Expose distinct base and adapter model IDs, for example
`meta-models/Muse-Glimmer-1.5-30B` and `sft`. Then:

```powershell
python src/eval_harbor.py --all --sft_model sft --endpoint http://localhost:8000/v1 --dataset terminal-bench@2.0 --limit 3 --out_dir results/preflight
```

`--sft_endpoint` supports a separate server. The script verifies served model IDs,
uses Harbor's `terminus-2` agent, and fails on missing rewards, infrastructure
errors, empty results, stale output folders, or mismatched paired task sets.
Live Docker/Harbor/inference is not covered by the synthetic CPU test.
