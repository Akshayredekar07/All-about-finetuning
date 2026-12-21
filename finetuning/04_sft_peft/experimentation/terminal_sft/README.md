# Terminal agent SFT

Goal: measure a base model against the same model after SFT on a terminal-agent benchmark.

Status (2026-12-21): restarted from scratch, no code yet. Old code and results are backed up in `D:\muse_sft_backup_2026-12-21`.

## Proposed experiment

| Setting | Choice |
|---|---|
| Base model | Qwen3-8B |
| Data | Nemotron-Terminal-Corpus, code and SWE adapter subsets |
| Method | LoRA |
| Max length | 32,768 train, 40,960 eval |
| Learning rate, epochs | 2e-5, 2 |
| Benchmark | Terminal-Bench 2.0, 89 tasks, 3 repeats, Terminus 2 agent |

Risks: the LoRA gain is unknown, and the base solves only about 2 of 89 tasks. Still to verify: Harbor serves Terminal-Bench 2.0, and 32k training fits the GPU.

## Gates

Run in order and stop at the first failure.

| Gate | Pass condition |
|---|---|
| 1. Data (CPU) | At least 20,000 rows fit 32k, no benchmark overlap |
| 2. Format (CPU) | 20 rendered rows match what Terminus 2 sends and parses |
| 3. Harness | A strong API model solves some of 5 tasks |
| 4. Base | 5 tasks run cleanly, then the full set |
| 5. Smoke | LoRA overfits 20 rows, adapter reloads and serves |
| 6. Pilot | 2,000 rows, validation loss below the base |
| 7. Full | Train, then evaluate exactly as in gate 4 |

Claim an improvement only if a paired per-task test gives p below 0.05.

## Reference results

From the [Nemotron-Terminal paper](https://arxiv.org/html/2602.21193), Qwen3-8B on Terminal-Bench 2.0. The paper does not describe a LoRA setup.

| Training data | Rows | Score |
|---|---:|---:|
| None | 0 | 2.47 ± 0.5 |
| Code adapters | 31,960 | 6.29 ± 1.65 |
| SWE adapters | 31,661 | 7.02 ± 2.13 |
| Adapters and synthetic | full mix | 13.0 ± 2.2 |

## Why the first attempt failed

- 96.9% of scanned rows were over the 4,096-token limit and were dropped.
- 80% of usable rows fell into one similarity group.
- Training used 4k context, evaluation 131k.
- The base, Muse Glimmer 1.5 30B, [already scores 34.9% on Terminal-Bench 4.1](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).

## Rules from the old failures

- Launch jobs from Python, always detached.
- Run a pinned git commit, never a generated copy of the source.
- One config value sets both server and client context limits.
- Send subprocess output to a file.
- Read the trial exception before changing concurrency.
- After any cancel, stop leftover model servers and Modal containers.

## Code layout

```
config.yaml    all settings
data.py        filter, split, leak check
train.py       LoRA training
evaluate.py    serve, run benchmark, compare
```

Add a file only when it has working code. Commit it to git then.
