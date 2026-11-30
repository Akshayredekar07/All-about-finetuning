# **08 – Evaluation Harnesses**

Running standard benchmarks with `lm-evaluation-harness` and similar tools, and comparing a base model with a fine-tuned one.

Lab: `14_evaluation_harnesses`. Read note 07 first.


## **What you will learn**

- What a harness does and what it scores
- Multiple-choice scoring by log-likelihood versus free generation
- Running a small benchmark, saving results, comparing two models
- Why scores differ between setups

---

## **Installation**

```bash
pip install -U lm_eval
lm-eval --help
lm-eval --tasks list
```

---

## **1. What a harness does**

A harness fixes the benchmark data, the prompt format, the number of few-shot examples, the scoring rule, and the metric, so two people get comparable numbers.

| Scoring mode | How | Example tasks |
|---|---|---|
| Log-likelihood (multiple choice) | compute the probability of each answer text given the prompt; the highest wins | HellaSwag, ARC, MMLU, PIQA |
| Generation | the model writes an answer; it is checked against a reference | GSM8K (math), TriviaQA |
| Perplexity | NLL on a text set | WikiText |

### **Worked log-likelihood choice**

Prompt: "The capital of France is". Options and log-probabilities of each continuation: Paris −1.2, Lyon −4.5, Rome −5.0. The highest (Paris) is chosen. Variants normalize by length (`acc_norm`) so longer options are not penalized unfairly.

Because scoring depends on the prompt template, few-shot count, and normalization, **the same model gets different scores under different harness settings**.

---

## **2. Running a benchmark**

Shape of the command (verify flags with `--help`):

```bash
lm-eval \
  --model hf \
  --model_args pretrained=Qwen/Qwen3-1.7B,dtype=bfloat16 \
  --tasks hellaswag,arc_easy \
  --num_fewshot 0 \
  --batch_size auto \
  --limit 100 \
  --output_path ../outputs/harness/base
```

| Flag | Meaning |
|---|---|
| `--model hf` | load with Transformers |
| `--model_args` | model name and loading options (a `dtype=` form in v5; check your version) |
| `--tasks` | comma-separated task names |
| `--num_fewshot` | examples placed in the prompt |
| `--limit` | evaluate only N examples per task, for a smoke test. **Never report a limited run as a result** |
| `--batch_size` | `auto` finds the largest that fits |
| `--output_path` | where JSON results go |

From Python:

```python
import json
import lm_eval

results = lm_eval.simple_evaluate(
    model="hf",
    model_args="pretrained=openai-community/gpt2",
    tasks=["arc_easy"],
    num_fewshot=0,
    limit=50,
)
print(json.dumps(results["results"], indent=2, default=str))
```

---

## **3. Compare base and fine-tuned**

```python
def compare_runs(base, tuned, metric="acc,none"):
    """Print a table of one metric for two result dicts from lm_eval.simple_evaluate."""
    print(f"{'task':20s} {'base':>8s} {'tuned':>8s} {'delta':>8s}")
    for task in base["results"]:
        b = base["results"][task].get(metric)
        t = tuned["results"][task].get(metric)
        if b is None or t is None:
            continue
        print(f"{task:20s} {b:8.3f} {t:8.3f} {t - b:+8.3f}")
```

(Key names such as `acc,none` depend on the harness version; print `results["results"]` first.)

For a LoRA model pass `pretrained=BASE,peft=path/to/adapter` (check the docs of your version). What to look for after fine-tuning: the target task should improve, while general benchmarks should not collapse (catastrophic forgetting). A drop of several points on general tasks is a warning.

---

## **4. Why scores differ from published numbers**

| Cause | Check |
|---|---|
| different few-shot count | match the paper's setting |
| different prompt template or chat template | harness version and template flags |
| normalized vs raw accuracy | which metric key you read |
| `--limit` left on | rerun without it |
| different precision (4-bit vs bf16) | state it with the result |
| contamination | benchmark text may sit in the model's training data |

---

## **5. Judging a custom task**

For your own data, write a small evaluation set (50 to 200 examples) with fixed prompts and a rule-based check, and run it with the same code for every model. Use the harness for standard benchmarks; use your own script when the task is specific to your project.

---

## **Pitfalls**

| Symptom | Cause | Fix |
|---|---|---|
| command not found or flag error | version differences | `lm-eval --help` |
| out of memory | batch too big | smaller `--batch_size` or a quantized load |
| scores far from the paper | different setup | align few-shot, metric, template |
| results differ between runs | sampling in a generation task | greedy decoding, fixed seed |
| gated dataset errors | needs Hub login or accepted terms | read token (Stage 00) |
| cache fills the disk | datasets cached | caches are set by `hf_utils.setup()`; keep them under `00_platform/datasets/downloads/` |

---

## **Lab map**

| Lab | Covers |
|---|---|
| `14_evaluation_harnesses` | print the task list, run a 50-example smoke test, full small run, save JSON to `outputs/`, compare two models with `compare_runs`, note every setting |

Result to save: `results/harness_comparison.md`, with the exact command, the harness version, and the settings.