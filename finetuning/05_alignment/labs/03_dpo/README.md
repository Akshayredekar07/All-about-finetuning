# Lab 03: DPO on Hugging Face Jobs

Generate tool-call preference pairs, train a LoRA adapter, and compare the base and DPO models on the same held-out rows. **Local execution is CPU-only. All GPU work runs on HF Jobs.**

The HF Jobs pattern comes from `04_sft_peft/experimentation/terminal_sft`: clone a pushed Git commit, pass the token as a secret, use private Hub repositories, reserve cost before submission, and enforce a job timeout. Its 30B model, measured timings, H200 selection, and $30 budget do not transfer to this 0.8B DPO experiment.

## First: offline CPU test

From the repository root, use the working project environment:

```powershell
.\.venv\Scripts\python.exe finetuning\05_alignment\labs\03_dpo\cpu_smoke.py
```

This builds a tiny random GPT-2 and tokenizer locally, checks the handwritten DPO loss, runs two LoRA DPO updates and validation, saves the adapter, reloads it, and checks that weights changed and logits are finite. No Hub downloads or credits. The success record is `outputs/cpu-smoke/passed.json`. Synthetic examples are reused for validation only for this wiring test; they measure no generalization. This does not validate Qwen's tool template, actual data access, GPU memory, or output quality.

For a fresh environment, install PyTorch for CPU locally, then install `requirements.txt`. GPU jobs use the CUDA PyTorch container in `hf_jobs.json`. Dependency pins match the existing workspace packages; the cloud image combination still needs the GPU smoke test.

## Then: HF GPU smoke stages

Run the following commands from this folder with the project Python executable (relative path `..\..\..\..\.venv\Scripts\python.exe`). Authenticate using `hf auth login`. The token needs Jobs and private repository access, plus access to `Salesforce/xlam-function-calling-60k` after accepting its terms.

1. The total DPO allowance in `hf_jobs.json` is $10 (`budget_usd: 10.0`), as approved. Check namespace and private repository names.
2. Commit and push the DPO files. Supply that exact 40-character Git SHA as `<CODE_SHA>`; local uncommitted code is never uploaded by the launcher.
3. Preview a stage; add `--submit` to actually start it. Preview has no network calls and spends nothing.

```powershell
python launch.py prepare --smoke --revision <CODE_SHA>
python launch.py prepare --smoke --revision <CODE_SHA> --submit
# Wait for completion. Copy DATA_REVISION from the job log.
python launch.py train --smoke --revision <CODE_SHA> --data-revision <DATA_SHA> --submit
# Wait for completion. Inspect GPU peak memory and adapter reload in logs.
# Find the runs repo commit SHA after upload and use the training job ID below.
python launch.py eval --smoke --revision <CODE_SHA> --adapter-run <TRAIN_JOB_ID> --adapter-revision <RUNS_SHA> --submit
python launch.py status
```

`python` above means the project environment Python. Actual submissions require a passed CPU smoke marker. Full stages additionally require a completed GPU training smoke recorded in the local ledger. Zero usable preference pairs cause training to stop; inspect preparation output and increase the tiny prompt sample if needed. Pair generation and training are separate so `audit.jsonl` and `review_train.jsonl` can be reviewed before real training. Keep the data SHA printed by each prepare job; later uploads may replace the default branch files.

After the smoke stages pass, repeat `prepare`, `train`, and `eval` without `--smoke`, using the new full data SHA and resulting training job ID. Full defaults: 1000 training prompts, 200 validation prompts, 8 samples per prompt, 1536-token training cap, batch size 1, accumulation 8, and 500 held-out validation examples for paired evaluation. The 1800-second timeout is an initial smoke limit, not a runtime estimate for full runs: measure throughput and explicitly set a suitable timeout and budget before full submission.

## GPU requirements and cautions

- Initial candidate: `l4x1` (24 GB class), for this 0.8B LoRA model at short context. This is a planning choice, not a measured fit guarantee. Inspect the GPU name, actual VRAM, peak allocation, and job metrics before scaling. Start eval with batch size 1.
- DPO scores chosen and rejected completions plus a frozen reference. The LoRA reference uses the base with adapters disabled; it avoids loading another full reference model, but still adds compute. SFT memory/timing measurements do not predict DPO cost.
- Memory grows with prompt plus completion length, batch size, and generation samples. Preparation generates 2 samples together in smoke mode and 8 in full mode; reduce `--samples` in the worker before moving to a larger GPU if this runs out of memory. Training filters overlong pairs rather than cutting answers; inspect retained row counts.
- BF16 is selected when supported, otherwise FP16 on CUDA; CPU uses FP32. Gradient checkpointing is enabled. No 4-bit quantization or FlashAttention installation is assumed.
- Each stage has a hard HF timeout, including startup. Outputs upload at normal completion and on ordinary Python failures; forced timeouts or container kills can lose unsaved work. Leave upload time in the timeout. Do not assume a checkpoint was uploaded until its Hub files exist.
- Prices are fetched live before submission. `data/hf_spend.json` reserves rounded-up timeout cost. Reservations are conservative and never automatically refunded; `status` prints the local ledger only. It covers this launcher and workspace, not other jobs or machines. An uncertain submission keeps its reservation; inspect HF Jobs before retrying. Preserve the ledger.
- New artifacts go to private data and runs repositories. The launcher refuses an existing public destination. The HF token is passed using Jobs secrets and never written to config or printed. GPU scripts run only in HF Jobs; local shared model loading masks CUDA.

Use the [official HF Jobs guide](https://huggingface.co/docs/huggingface_hub/guides/jobs) for job logs, cancellation, and current hardware details.

## Files and limits

`prepare.py` builds and audits pairs; `train_dpo.py` trains LoRA; `evaluate.py` scores and compares; `infer.py` handles one query; `dpo_loss.py` checks the loss; `common.py` contains scoring, splitting, and model loading. `launch.py`, `hf_worker.py`, and `hf_jobs.json` manage cloud execution.

The default is `Qwen/Qwen3.5-0.8B`, not your own SFT checkpoint. To use a merged SFT model, update the worker commands consistently for preparation, training, reload, and both evaluation modes. Model and source dataset revisions are currently unpinned; code, prepared data, and evaluation adapters are pinned. Pin source revisions before claiming exact reproducibility. There are no refusal, BFCL, or GSM8K regression checks. The final test split remains untouched by the worker; reserve it for the final comparison. No improvement claim follows from smoke tests.

Initial planning estimate on L4 ($0.80/hour when checked): three 30-minute GPU smoke caps $1.20; pair generation 2â€“4 hours $1.60â€“$3.20; training 0.5â€“2 hours $0.40â€“$1.60; paired evaluation 0.5â€“1 hour $0.40â€“$0.80. Total allowance $3.60â€“$6.80; consider $8â€“$10 including retry headroom. These are unmeasured planning ranges, not completion guarantees. Re-estimate from smoke throughput before full jobs. The approved total budget cap is $10.

The full pair-generation setting requests at most 9,600 candidate answers (1,200 prompts × 8), each capped at 256 new tokens: up to 2,457,600 generated tokens. Paired validation requests 1,000 answers (500 rows × two models), capped at 256,000 generated tokens. Training keeps at most two pairs per training prompt before length filtering. Actual EOS lengths and retained pairs determine runtime; use GPU-smoke throughput to replace the planning ranges.

Dataset access troubleshooting: if preparation fails with `DatasetNotFoundError` mentioning a gated dataset, request access at https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k using the same account as the job token. After approval, run `python launch.py check-access` locally. This uses no GPU and submits no job. Preparation and evaluation submissions now check source dataset access before reserving cost or submitting. A fine-grained token must also permit this gated dataset. Keep failed-job reservations in the ledger.

GPU compiler troubleshooting: TRL uses a Triton fused loss on CUDA. The runtime image does not include a C compiler by default. The launcher installs `build-essential` when GCC is missing, sets `CC` to GCC, and initializes the Triton CUDA driver before loading the model. A `Failed to find C compiler` error occurs before training updates and is separate from the optional `causal_conv1d` / `flash-linear-attention` performance warnings. After updating and pushing the launcher, retry the training smoke using the existing prepared-data revision; pair generation does not need to be repeated.

Preparation sizing: `launch.py prepare` accepts `--train-prompts`, `--val-prompts`, and `--samples`, with positive integer values. Existing smoke and full defaults remain the same. Before scaling from smoke (two candidates) to full preparation (eight candidates), time a pilot: `python launch.py prepare --revision <CODE_SHA> --train-prompts 50 --val-prompts 10 --samples 8 --timeout 1800 --submit`. This uses the same ledger and cap; use its progress timings to size the full job. `--timeout` overrides the job timeout in seconds and is included in its cost reservation. A pilot uploads a new prepared-data revision; preserve each revision SHA and review its audit before training.

Combined training and evaluation: `python launch.py train-eval --revision <CODE_SHA> --data-revision <DATA_SHA> --timeout 10800 --submit` runs one full DPO epoch, uploads the adapter, checks reload, then evaluates base and DPO on the same 500 validation prompts and compares them. All stages execute inside one HF GPU Job, so the laptop may disconnect after submission. A training error prevents evaluation. The three-hour timeout covers setup, training, evaluation, and uploads together; it is not a completion guarantee. The adapter is uploaded before evaluation so an evaluation failure does not discard successful training. Logs and evaluation predictions upload under `runs/<JOB_ID>/outputs/` in the private runs repository, including `workflow.log`. The existing budget ledger reserves the entire combined timeout. No final test-split evaluation runs automatically.

End-of-turn regression fix: the source model text config uses `<|endoftext|>` (248044), while its chat tokenizer uses `<|im_end|>` (248046). DPOTrainer aligns training to the tokenizer EOS, but the old shared inference loader restored only the base model stop token. The full run then continued into invented turns and repeated calls. `load_model` now adds the chat EOS to the existing generation stop tokens for both base and adapter evaluation, preparation, and inference. `python test_generation.py` reproduces the stop mismatch with a tiny random CPU model and verifies the fix. Re-evaluate the saved adapter with the corrected loader before deciding whether retraining is needed. Historical base and DPO scores used the old stopping settings and should both be recomputed; no recovery claim is established by the CPU test.
