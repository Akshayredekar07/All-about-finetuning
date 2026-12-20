# **Muse Glimmer 1.5 Terminal SFT — Plan**

*SFT on terminal agent trajectories, evaluated on Terminal-Bench 4.1*

Status: draft, 2026-12-20. Owner: Akshay. Predecessor: Project 1 (Qwen3-0.6B text-to-SQL LoRA SFT).

Legend: **[verified]** means I read it in current docs. **[verify]** means it is an assumption or a conflict between sources, and Phase 0 must settle it before you spend real GPU money.

---

## **1. Goal and success criteria**

**Goal:** measure whether supervised fine-tuning of Muse Glimmer 1.5 (30B, Apache 2.0) on terminal agent trajectories improves task completion on Terminal-Bench 4.1, with a clean base-vs-SFT comparison on identical settings.

| Item | Definition |
|---|---|
| Primary result | Task completion rate, base vs SFT, on Terminal-Bench 4.1, with Wilson intervals and paired McNemar, same harness commit, same serving settings |
| Success | A statistically supported gain (McNemar p < 0.05) on held-out terminal tasks, with no meaningful regression on general-capability checks |
| Acceptable outcome | A well-documented null or negative result. Glimmer 1.5 is already post-trained for agentic work, so a flat result is plausible and still publishable. |
| Out of scope | Official leaderboard submission, RL/GRPO, BFCL tool calling (covered in a separate plan) |

Why Terminal-Bench 4.1: open (Apache 2.0), real terminal sandbox with verifiable task completion, 66 tasks (63 CPU-only), deterministic pass/fail per task via test scripts **[verified]**. Base reference: Glimmer 1.5 scores 34.9% under Artificial Analysis's harness **[verified]** — significant headroom exists.

---

## **2. Findings that shape this plan**

| # | Finding | Consequence |
|---|---|---|
| 1 | Meta's 1.5 post-training docs document **RL only** (TitanRL GRPO, verified on 8×B200). The documented SFT recipes (Axolotl, TRL) are for **1.0**. **[verified]** | SFT on 1.5 is unproven. Phase 0 has a hard SFT smoke-test gate with a fallback to 1.0. |
| 2 | 1.5 uses a **different chat template and checkpoint** than 1.0. The 1.5 template takes `reasoning_effort` low/medium/high/xhigh. Reasoning is always on. **[verified]** | Render training data with the 1.5 template only. Never reuse 1.0 templates or settings. |
| 3 | TRL's `assistant_only_loss` needs `{% generation %}` markers. TRL ships patched templates for **1.0** (`muse_glimmer`, `muse_glimmer_v2`). Nothing confirmed for 1.5. **[verified for 1.0, verify for 1.5]** | Likely need our own training template or a manual loss mask. Check the mask in Phase 0. |
| 4 | Meta warns that fine-tuning only on final answers "may suppress" chain-of-thought. **[verified]** | Terminal trajectories include reasoning + commands + outputs. Track reasoning-token counts before and after. |
| 5 | **Parser name conflict.** Meta's 1.5 docs say `--tool-call-parser muse --reasoning-parser muse`. The vLLM recipe uses `muse_glimmer`. **[verify]** | Phase 0 tests both and records which works. |
| 6 | BF16 weights are 59.6 GB. The INT4 checkpoint is listed "not loadable" in the vLLM recipe table. **[verified]** | Evaluate in BF16 on an 80 GB GPU. Do not plan on serving INT4. |
| 7 | Terminal-Bench has only 66 tasks — one pass has a 95% interval of about ±11 points. **[verified]** | Use a larger held-out dev set of Docker-verified tasks (a few hundred) as primary; Terminal-Bench 4.1 as the external check. |
| 8 | Terminal-Bench task files carry canary strings that ask not to be trained on. **[verified]** | A leakage/canary gate is mandatory before training and before publishing. |
| 9 | Terminal trajectories average ~10K tokens each. **[verified]** | Needs 80 GB GPU for training; truncation strategy required. Cap at 4K-8K tokens initially. |

---

## **3. Experimental design**

### **3.1 Arms**

| Arm | Model | Notes |
|---|---|---|
| Base | Muse-Glimmer-1.5-30B (BF16) | No adapter |
| SFT-A | Base + LoRA trained on public terminal agent trajectories | Mirrors Project 1 approach |
| SFT-B (optional) | Base + LoRA trained on verified self-generated trajectories | Keeps the model's own reasoning format |

### **3.2 Evaluation settings (identical for every arm)**

| Setting | Value | Source |
|---|---|---|
| Harness | Harbor (Terminal-Bench runner), version pinned in Phase 0 | **[verify]** |
| Primary dev set | Few hundred held-out Docker-verified terminal tasks (curated in Phase 2) | Our construction |
| External check | Terminal-Bench 4.1 (66 tasks, 63 CPU-only) | **[verified]** |
| Reasoning effort | `medium` for all tasks. Same for all arms. | Meta's effort guide **[verified]** |
| Sampling | temperature 1.0, top_p 0.95, top_k 64 (Meta's recommendation) | **[verified]** |
| Repeats | 3 runs per arm on Terminal-Bench, then majority per task | Task completion is stochastic |
| Max turns | 30 interaction turns per task | Harbor default **[verify]** |
| Stop tokens | Stop on `<\|eot\|` only, never `<\|eom\|>` | **[verified]** |
| Serving | vLLM, `--generation-config auto`, `--max-model-len 32768`, BF16 on 80 GB | **[verified]** |
| Sandbox | Docker container per task, CPU-only for 63/66 tasks | **[verified]** |

### **3.3 Statistics**

- Per task: pass/fail (binary), Wilson 95% interval on aggregate completion rate, paired McNemar on per-task majority outcome (2 of 3 runs).
- Report per-task-category breakdown (file operations, software engineering, system administration, etc.).
- Report token counts (reasoning, commands, total output) per arm as a secondary metric.
- No checkpoint selection on the eval set. Epochs and learning rate are fixed in advance and tuned only on a validation split of the training data.

### **3.4 Retention and regression checks**

| Check | Purpose |
|---|---|
| Small general-capability probe (instruction following, e.g. via lm-evaluation-harness) **[verify availability and cost]** | Meta recommends tracking one |
| Mean output tokens and reasoning tokens | Detects suppressed reasoning |
| Base vs SFT on out-of-domain tasks (e.g., simple QA) | Catches catastrophic forgetting |

---

## **4. Phases**

### **Phase 0: Feasibility gates (cap: 1 to 2 days)**

All four gates must pass before Phase 2. Run on one `a100-large` (80 GB, $2.50/h) with a job timeout.

| Gate | Test | Pass condition |
|---|---|---|
| G0.1 Serve | `vllm serve meta-models/Muse-Glimmer-1.5-30B` with both parser spellings (`muse`, `muse_glimmer`), vLLM at least 0.35 | Model responds to a simple terminal command request, reasoning in `message.reasoning`, no leaked text |
| G0.2 Harbor wiring | Run Harbor against the local server. Check Docker sandbox works on HF Jobs. | 5 terminal tasks complete end to end (agent interacts with sandbox, tests pass/fail correctly) |
| G0.3 SFT smoke | 20 to 50 LoRA steps on 1.5 with TRL + PEFT, 1.5 template, assistant-only loss on terminal trajectory data | (a) mask covers only assistant tokens (decode and inspect), (b) loss decreases, (c) adapter reloads, (d) served adapter output differs from base |
| G0.4 Adapter serving | Serve base + adapter via `--enable-lora`, or merge into BF16 and serve | Same Harbor smoke passes on the adapter |

**If G0.3 fails and cannot be fixed in about 1 day:** fall back to Muse Glimmer **1.0**, using Meta's documented Axolotl QLoRA recipe. Record the deviation prominently.

**If G0.2 fails (Docker unavailable on HF Jobs):** fall back to local Docker or a cloud VM with Docker for evaluation only; training still runs on HF Jobs.

### **Phase 1: Base evaluation and gate (about 1 day)**

1. Run the full evaluation of Section 3.2 on the base model, 3 repeats on Terminal-Bench 4.1.
2. Curate and verify the held-out dev set (see Phase 2, step 1).
3. Run base model on the held-out dev set.
4. **Gate rule (fixed now, before seeing results):** if base completion rate on the dev set is above 70%, stop and write a "no headroom" report. If below 70%, proceed.
5. Freeze the target task list, the evaluation config and the harness commit in a manifest file.

### **Phase 2: Data (about 2 days, parallel with Phase 1)**

| Source | License | Use | Caveat |
|---|---|---|---|
| Nemotron-Terminal-Corpus (366k) | CC-BY-4.0 **[verified, third-party]** | Primary SFT data — diverse terminal trajectories | Check trajectory quality; filter failures |
| LiteCoder-Terminal-SFT (11k) | MIT **[verified, third-party]** | Additional diversity | Smaller set; check overlap with Nemotron |
| Self-generated (optional) | — | Verified base-model trajectories on dev-like tasks | Only if public data is insufficient |

Steps:

1. **Curate held-out dev set:** collect a few hundred terminal tasks (from Terminal-Bench-style task definitions, excluding the 66 official ones). Verify each task's Docker sandbox and test script works. This is the primary eval set.
2. Download and inspect Nemotron-Terminal-Corpus and LiteCoder-Terminal-SFT. Filter for successful trajectories only (tasks that completed).
3. Convert every example to Glimmer 1.5's native format: system prompt + user task + assistant turns (reasoning + command + observation), rendered by the **1.5** chat template. Inspect 20 rendered samples by eye.
4. **Canary/leakage gate** (script must pass before every training run and before publishing): drop any row whose task description matches (exact, or word-set Jaccard ≥ 0.85) any Terminal-Bench 4.1 task or any held-out dev set task. Check for canary strings.
5. Dedupe within training data (hash on task + first command).
6. Size: start at 5,000 trajectories. Hold out 5% as a training-distribution validation split.
7. Cap sequence length at 4,096 tokens initially (trajectories average ~10K; truncate or filter longest).
8. Record dataset revisions and SHA-256 hashes in a manifest.

### **Phase 3: Training (about 1 to 2 days)**

**Hardware:** BF16 LoRA, one GPU with at least 80 GB. HF's blog lists LoRA SFT on 1×H100 80 GB with microbatch 1 and gradient checkpointing **[verified]**. Prefer `h200` (141 GB, $5/h) for headroom with longer sequences. `a100-large` is tight at 4K sequences. Fallback: QLoRA (fits `l40sx1`, 48 GB, $1.80/h).

**Starting hyperparameters** (Meta's guidance ranges; tune only on the validation split):

| Setting | Value |
|---|---|
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Targets | Attention projections (q, k, v, o) first. All-linear as optional ablation. |
| Learning rate | 1e-4 to 2e-4, cosine, warmup 0.05 |
| Epochs | 2 (fixed in advance) |
| Effective batch | 16 to 32 via gradient accumulation |
| Max length | 4,096 (increase to 8K if VRAM allows) |
| Loss | Assistant tokens only, verified in G0.3 |
| Seed | 42 |

Run order: SFT-A at 5k trajectories first. If budget allows, an optional 1k vs 5k comparison to mirror Project 1's data-size study.

### **Phase 4: Final evaluation (about 1 day)**

1. Serve each adapter and run the Section 3.2 protocol on both the held-out dev set and Terminal-Bench 4.1, 3 repeats.
2. Compute Section 3.3 statistics and Section 3.4 checks.
3. Error analysis: bucket failures (wrong command, wrong file path, missed step, timeout, parse failure, sandbox error).

### **Phase 5: Publish (about 1 day)**

- Adapter repo with model card (reuse the structure of the Project 1 README: quick start, prompt/template format, results, limitations, citation).
- **Make the run archive public** or remove its links.
- Repository docs: `USAGE.md`, `HF_RUN.md`, plan, write-up.
- License note: Apache-2.0 for Glimmer and Terminal-Bench/Harbor; CC-BY-4.0 attribution for Nemotron-Terminal-Corpus; MIT for LiteCoder-Terminal-SFT.

---

## **5. Compute and budget**

HF Jobs is pay-as-you-go, billed per minute. These are **caps to set as job timeouts**, not predictions. Real runtimes are unknown until Phase 0 measures tokens per second.

| Phase | Hardware | Cap | Cost cap |
|---|---|---|---|
| 0 Gates | a100-large ($2.50/h) | 6 h | $15 |
| 1 Base eval | a100-large + local Docker | 6 h | $15 |
| 3 Training | h200 ($5/h) | 8 h | $40 |
| 4 Eval (2 adapters) | a100-large + local Docker | 12 h | $30 |
| Contingency | | | $20 |
| **Total cap** | | | **about $120** |

**Docker requirement:** Terminal-Bench tasks need Docker sandboxes. If HF Jobs doesn't support Docker-in-Docker, run evaluation on a local machine or cloud VM with Docker, and only training on HF Jobs. Verify in Phase 0 (G0.2).

Upload `result/` and logs to the run archive at the end of every job so a timeout does not lose work.

---

## **6. Repository layout**

```
muse_sft_terminal/
  PLAN.md                # this file
  .gitignore             # exclude data, checkpoints, logs, outputs, secrets
  configs/               # training and eval configs
  src/                   # source scripts (prep_data, train_lora, eval, etc.)
  data/                  # gitignored — prepared datasets
  checkpoints/           # gitignored — training checkpoints
  logs/                  # gitignored — training and eval logs
  outputs/               # gitignored — model outputs and adapters
  results/               # gitignored — evaluation results
```

Source scripts (to be added in `src/`): `prep_data.py` (convert, mix, dedupe, canary/leakage gate), `leak_check.py` (must pass before training and publishing), `train_lora.py` (TRL + PEFT, 1.5 template, assistant-only loss), `serve_and_eval.sh` (vLLM up, Harbor eval, upload), `stats.py` (Wilson, McNemar, token stats), `hf_job.py` (job runner).

---

## **7. Optional arm SFT-B: verified self-distillation**

Rationale: Glimmer reasons by default and Meta warns that answer-only SFT can suppress that. SFT-B keeps the model's own reasoning format.

1. On training prompts, sample N completions from the **base** model at the evaluation settings.
2. Keep only completions whose terminal commands execute successfully in the sandbox (verified by running them).
3. Fine-tune on the kept samples (reasoning included) with the same recipe.

Run it only if SFT-A shows reasoning collapse or a regression.

---

## **8. Risks**

| Risk | Likelihood | Mitigation |
|---|---|---|
| SFT on 1.5 has no documented recipe, template or mask problems | Medium | G0.3 gate, own training template, fallback to 1.0 |
| Parser mismatch between docs (`muse` vs `muse_glimmer`) | Medium | G0.1 tests both |
| Docker unavailable on HF Jobs | Medium | G0.2 gate, fall back to local/VM for eval only |
| No headroom: base is already strong on terminal tasks | Low (base is 34.9%) | Phase 1 gate and a "no headroom" report as a valid outcome |
| SFT on third-party data regresses a heavily post-trained model | Medium | Retention checks, low LR, attention-only LoRA, small epochs |
| Reasoning suppressed | Medium | Token-count tracking, SFT-B |
| Train/test leakage via canary strings or task overlap | Medium | `leak_check.py` gate, exclude official TB tasks from training |
| Trajectory length exceeds context (avg ~10K tokens) | High | Truncate at 4K-8K, filter longest trajectories |
| Small eval set (66 tasks) gives noisy signal | High | Larger held-out dev set as primary, TB 4.1 as external check |
| 1.5 is new, tooling changes fast | High | Pin versions in the manifest, re-check docs before each phase |
| Cost overrun | Low to medium | Job timeouts, artifact upload each job, caps above |

---

## **9. Open items to settle in Phase 0**

1. Which vLLM version and parser spelling works for 1.5.
2. Whether Docker works on HF Jobs (or need local/VM for eval).
3. Whether TRL recognizes the 1.5 template, or we need a patched training template.
4. Whether `--enable-lora` works for 1.5 adapters, or merging is required.
5. Measured tokens per second for LoRA training and for terminal agent generation.
6. Nemotron-Terminal-Corpus and LiteCoder-Terminal-SFT dataset card licenses (confirmed on the cards).
7. Which general-capability probe is cheap enough.
8. Harbor harness version and compatibility with the vLLM server endpoint.

---

## **Appendix A: Command sketches (from the cited docs; adjust after Phase 0)**

```bash
# Serve (Meta 1.5 docs). Try --*-parser muse first, then muse_glimmer.
vllm serve meta-models/Muse-Glimmer-1.5-30B \
  --reasoning-parser muse --tool-call-parser muse \
  --enable-auto-tool-choice --max-model-len 32768 \
  --generation-config auto

# Run Terminal-Bench via Harbor against the running server
harbor run --model MODEL_NAME --endpoint http://localhost:8000/v1 \
  --output-dir ./results

# Hardware list and live availability
hf jobs hardware
```

## **Sources**

- Meta, Muse Glimmer post-training docs (1.5 RL-only, 1.0 SFT): https://dev.meta.ai/docs/muse-glimmer/post-training
- Meta, run inference (vLLM flags for 1.5): https://dev.meta.ai/docs/muse-glimmer/deploy
- Meta, recommended settings (reasoning effort, stop tokens, parsers): https://dev.meta.ai/docs/muse-glimmer/settings
- vLLM recipe for Muse-Glimmer-1.5-30B: https://recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B
- TRL Glimmer template PR: https://github.com/huggingface/trl/pull/8467
- Muse Glimmer 1.5 post and model card: https://research.meta.ai/blog/muse-glimmer-1-5 · https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B
- Hugging Face blog on Glimmer (BF16 LoRA 1×80 GB): https://huggingface.co/blog/muse-glimmer
- Terminal-Bench: https://www.tbench.ai/ · Harbor harness: https://github.com/laude-institute/harbor
- Nemotron-Terminal-Corpus: https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus
- LiteCoder-Terminal-SFT: https://huggingface.co/datasets/LiteCoder/LiteCoder-Terminal-SFT
- HF Jobs hardware and pricing: https://huggingface.co/docs/hub/jobs-pricing
- Unsloth Glimmer fine-tuning guide (1.0): https://unsloth.ai/docs/models/muse-glimmer/train

## Implementation correction (2026-12-20)

The earlier readiness summary was premature. The runnable configuration is now
`configs/train_config.yaml`; it pins model/data revisions and the Terminal-Bench
2.0 task source. Older mentions of Terminal-Bench 4.1, dataset success filtering,
old dependency pins, and command sketches above are superseded by USAGE.md.
The corpus does not include per-row success evidence: curated vs strict policy
is explicit and unknown-success counts are recorded. Local CPU validation uses
synthetic data only; real data sampling is restricted to the remote CPU check.
No GPU readiness or benchmark quality claim follows from a CPU-only pass.
