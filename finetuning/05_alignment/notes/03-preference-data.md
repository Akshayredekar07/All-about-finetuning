# **Preference Data**

*Stage 05 Alignment and Post-Training, note 03 of 10. DPO learns only what separates the chosen answer from the rejected one. This note shows how to build pairs from your own model's mistakes and how to check them before training.*

---

## **1. The Running Example: Which Pairs Are Worth Keeping?**

Take r1 (gold) and the five other answers from note 01.

| pair (chosen, rejected) | what the model can learn | decision |
|---|---|---|
| (r1, r2) | 6 am is not 18:00 | keep, hard negative |
| (r1, r3) | use a declared function | keep |
| (r1, r4) | make a call | keep a few, easy |
| (r1, r5) | close the tags | keep only if it happens often |
| (r1, r6) | "Pune International Airport is wrong" | **drop**, r6 is acceptable |

```mermaid
flowchart LR
    T["Train prompts"] --> S["Sample K answers each"]
    S --> C["Score with the verifier"]
    C --> P["Pair correct with wrong"]
    P --> F["Filter and balance"]
    F --> A["Audit by hand"]
    A --> J["pairs.jsonl"]
```

**What you will learn**

1. The row shape TRL expects and why this project uses plain strings.
2. Where good rejected answers come from.
3. How to filter, balance and audit pairs, with code.

---

## **2. What a DPO Row Looks Like**

### **2.1 The definition in plain words, then formal**

**Plain words.** One question, one better answer, one worse answer.

**Formal.** $D = \{(x_i, y_{w,i}, y_{l,i})\}_{i=1}^{N}$, where both answers respond to the same prompt $x_i$.

```text
{"prompt": "<rendered chat prompt with tools>",
 "chosen": "<tool_call>...</tool_call><|im_end|>",
 "rejected": "<tool_call>...</tool_call><|im_end|>"}
```

**Why plain strings.** You render the prompt yourself with `apply_chat_template(..., tools=...)`, exactly as at evaluation, so training and evaluation see the same text. TRL also accepts message lists with a `tools` column. In TRL 1.20.0, for string rows, the end-of-sequence token is appended to `chosen` and `rejected` when it is missing.

**Beginner trap.** Rendering training prompts without tools. The model then learns to choose calls for tools it cannot see.

---

## **3. Where Rejected Answers Come From**

| source | how | strength | weakness |
|---|---|---|---|
| **on-policy sampling** | sample from the model you will train | its real mistakes | yield drops as the model improves |
| other small models | sample from other checkpoints | more variety | mistakes your model never makes |
| mutation | edit the gold call by rule | full control | can look artificial |

This project samples from its own SFT model first. That is a design choice. The TOUMAII dataset (2026) builds tool-calling pairs by sampling several small models, comparing each answer with the reference, and keeping only measurably different ones. It reports that 46.8% of candidates survived filtering.

**Chosen answer.** Prefer a sampled answer that scored `correct`, since it is in the model's own style. Otherwise render the gold call.

### **3.1 Refusal pairs**

xlam mostly teaches calling. To teach when **not** to call, remove the needed tool from the list.

| field | value |
|---|---|
| prompt | the cab request, but only `get_weather` is offered |
| chosen | "I cannot book a cab with the tools available." |
| rejected | a call to `get_weather`, or an invented `book_cab` |

Build such rows from **train** data only, check by hand that no remaining tool can do the task, and vary the refusal wording. A recent paper, Tools Inside-Out (2026), constructs refusal cases where a related but unsuitable tool is present.

---

## **4. Math Notation, Explained Step by Step**

### **4.1 Notation table**

| symbol | meaning | example |
|---|---|---|
| $K$ | samples per prompt | 8 |
| $p$ | chance one sample is correct | 0.6 |
| $N$ | prompts sampled | 5,000 |
| $L$ | mean tokens per sample | 80 |
| $q$ | share of bad pairs found in an audit | 0.07 |
| $n_a$ | pairs audited | 200 |

### **4.2 Will a prompt give a pair?**

If samples were independent with the same $p$:

$$P(\text{at least one wrong}) = 1 - p^K \qquad P(\text{at least one correct}) = 1 - (1-p)^K$$

**Worked example.** $p = 0.6$, $K = 8$:

$$1 - 0.6^8 = \boxed{0.983} \qquad 1 - 0.4^8 = \boxed{0.999}$$

**Extreme case.** For an easy prompt with $p = 0.99$, only $1 - 0.99^8 = 0.077$ of prompts give a wrong sample. Real prompts differ in difficulty, so expect a much lower yield than the average $p$ suggests.

### **4.3 Sampling cost**

$$\text{tokens} = N \times K \times L = 5000 \times 8 \times 80 = \boxed{3{,}200{,}000}$$

### **4.4 Audit uncertainty**

$$q \pm 1.96\sqrt{\frac{q(1-q)}{n_a}}$$

**Worked example.** 14 bad pairs in 200:

$$q = 0.07 \qquad \boxed{0.07 \pm 0.035}$$

So the true bad share could plausibly be about 10%. The approximation is rough when $q$ is near 0.

---

## **5. The Code**

### **5.1 File: `labs/02_preference_data/sample.py`**

Not run here. It reuses `data.py` from lab 01.

```python
# Concept: on-policy sampling
# Variables: K = samples per prompt; N = number of train prompts
# Logic: render prompt, sample K answers, save raw text
# Preconditions: MODEL points to your merged SFT model
# Time: O(N * K * L)  Space: O(K * sequence length)
# Dry run: 1 prompt -> 8 answers -> 1 JSONL line
import json

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from data import split_of, to_json_schema

MODEL, K, N = "path/to/merged-sft", 8, 5000
torch.manual_seed(42)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="auto").eval()

data = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
rows = data.filter(lambda r: split_of(r) == "train").shuffle(seed=42).select(range(N))

with open("samples.jsonl", "w", encoding="utf-8") as out:
    for r in tqdm(rows):
        tools = [to_json_schema(t) for t in json.loads(r["tools"])]
        prompt = tok.apply_chat_template([{"role": "user", "content": r["query"]}],
                 tools=tools, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95,
                                 num_return_sequences=K, max_new_tokens=512)
        new = gen[:, enc["input_ids"].shape[1]:]
        done = [(row == tok.eos_token_id).any().item() for row in new]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        out.write(json.dumps({"id": r["id"], "prompt": prompt, "tools": tools,
                  "gold": json.loads(r["answers"]),
                  "samples": [t for t, ok in zip(texts, done) if ok]}) + "\n")
```

Answers cut off by the token limit are dropped, so they do not become false "unparsable" negatives. Check that `tok.eos_token` is `<|im_end|>`.

### **5.2 File: `labs/02_preference_data/build_pairs.py`**

```python
# Concept: verifier-filtered pair construction
# Variables: per_prompt = max pairs per prompt; seen = distinct wrong answers
# Logic: score samples, choose one correct, keep distinct wrong ones
# Preconditions: tool_call.py importable; gold is non-empty
# Time: O(total characters)  Space: O(one prompt's samples)
# Dry run: [r1, r2, r2, r6] -> chosen r1; rejected r2; r6 -> review
import json

from tool_call import classify, keys_of, parse_calls

END = "<|im_end|>"

def render(call):
    lines = [f"<function={call['name']}>"]
    for k, v in call["arguments"].items():
        text = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else str(v)
        lines.append(f"<parameter={k}>\n{text}\n</parameter>")
    return "<tool_call>\n" + "\n".join(lines) + "\n</function>\n</tool_call>"

def looks_acceptable(text, gold, tools):
    calls = parse_calls(text, tools)
    if len(calls) != 1 or len(gold) != 1 or calls[0]["name"] != gold[0]["name"]:
        return False
    got, want = calls[0]["arguments"], gold[0]["arguments"]
    if got.keys() != want.keys():
        return False
    return all(set(str(want[k]).casefold().split()) <= set(str(got[k]).casefold().split())
               for k in want)

def pairs_for(row, per_prompt=2):
    tools, gold = row["tools"], row["gold"]
    labelled = [(t, classify(t, gold, tools)) for t in row["samples"]]
    chosen = next((t for t, lab in labelled if lab == "correct"),
                  "\n".join(render(c) for c in gold))
    pairs, review, seen = [], [], set()
    for text, label in labelled:
        if label == "correct":
            continue
        key = tuple(keys_of(parse_calls(text, tools))) or (label,)
        if key in seen:
            continue
        seen.add(key)
        item = {"id": row["id"], "prompt": row["prompt"], "chosen": chosen + END,
                "rejected": text + END, "type": label}
        if label == "wrong_arguments" and looks_acceptable(text, gold, tools):
            review.append(item)
        elif len(pairs) < per_prompt:
            pairs.append(item)
    return pairs, review

def main():
    kept, held = [], []
    with open("samples.jsonl", encoding="utf-8") as f:
        for line in f:
            p, r = pairs_for(json.loads(line))
            kept += p
            held += r
    for name, items in (("pairs.jsonl", kept), ("review.jsonl", held)):
        with open(name, "w", encoding="utf-8") as out:
            out.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    print("pairs", len(kept), "review", len(held))

if __name__ == "__main__":
    main()
```

`looks_acceptable` is a crude flag: it catches extra words such as "International". It misses other equivalents, such as two date formats, and it can flag a truly wrong value. Read the review file.

### **5.3 File: `labs/02_preference_data/audit.py`**

```python
# Concept: balance report and random audit sample
# Variables: by_type = pairs per failure type; gap = length ratio
# Logic: count types, measure lengths, write 200 pairs to read
# Preconditions: pairs.jsonl exists
# Time: O(pairs)  Space: O(pairs)
# Dry run: 3 pairs -> {"wrong_arguments": 2, "no_call": 1}
import json
import random
from collections import Counter

random.seed(42)
pairs = [json.loads(line) for line in open("pairs.jsonl", encoding="utf-8")]
by_type = Counter(p["type"] for p in pairs)
for name, n in by_type.most_common():
    print(f"{name:26s} {n:6d} {n / len(pairs):6.1%}")

gap = sorted(len(p["chosen"]) / len(p["rejected"]) for p in pairs)
print("median chosen/rejected length", round(gap[len(gap) // 2], 2))

with open("audit.jsonl", "w", encoding="utf-8") as out:
    for p in random.sample(pairs, min(200, len(pairs))):
        out.write(json.dumps({**p, "verdict": ""}, ensure_ascii=False) + "\n")
```

---

## **6. Quality Rules and Audit**

| check | why | project target |
|---|---|---|
| share of `wrong_arguments` | close pairs target real errors | at least 20% |
| largest failure type | one type can dominate training | under 60% |
| duplicate prompts | a few prompts get more weight | at most 2 pairs each |
| length ratio | the model may learn "longer is better" | report it, investigate far from 1 |
| bad-pair share in audit | wrong labels teach wrong behaviour | under 5% |

These targets are starting choices, not published standards.

**Audit verdicts.** Mark each pair `good`, `gold_wrong`, `rejected_acceptable` or `unclear`. If one cause repeats, fix the builder and rebuild. Do not only delete the rows you happened to read.

---

## **7. Lab 02 Tasks**

1. Run `sample.py` with `N = 100` and read 20 prompts with their samples.
2. Run the full sample on train rows only.
3. Build pairs, then read the review file.
4. Run the audit and label 200 pairs.
5. Add refusal pairs and report their share separately.
6. Save the dataset with the model revision, sampling settings and counts.

**Done when:** the table in section 6 is filled and no prompt id appears in validation or test.

---

## **8. Pitfalls and Limits**

1. **Pairs from validation or test rows.** This is leakage.
2. **Only easy negatives.** The model learns little about wrong values.
3. **Wrong gold labels.** A sampled answer may be right and the gold call wrong.
4. **All pairs from one failure type.**
5. **Reusing old pairs after retraining.** They no longer show the current mistakes.
6. **Trusting close pairs blindly.** Tools Inside-Out reports that in its DPO sweep the log-probability of preferred and rejected answers both fell. Log both during training (note 04).

---

## **9. Self-Test With Answers**

**Q1.** Why must r6 not be a rejected answer?

**Q2.** $p = 0.9$, $K = 4$. Find the chance of at least one wrong sample, assuming independence.

**Q3.** An audit finds 10 bad pairs in 100. Give the interval.

**Answers.**

**A1.** It is acceptable, so training would punish a valid answer.

**A2.** $1 - 0.9^4 =$ $\boxed{0.344}$.

**A3.** $0.1 \pm 1.96 \times 0.03 =$ $\boxed{0.1 \pm 0.059}$.

**Next:** note 04, DPO.

---

## **10. Sources and Verification**

- TRL 1.20.0 `dpo_trainer.py`: https://github.com/huggingface/trl/tree/v1.20.0
- TOUMAII: https://arxiv.org/html/2611.26722
- Tools Inside-Out: https://arxiv.org/abs/2612.35696
- xlam dataset card: https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k

The two 2026 papers are recent preprints, and only excerpts were read.

**Verification note.** `render`, `looks_acceptable`, `pairs_for` and the audit script ran on hand-made inputs. `sample.py` was only syntax checked.

## **Appendix. Glossary**

| term | meaning |
|---|---|
| **on-policy** | sampled from the model being trained |
| **hard negative** | a wrong answer close to the right one |
| **yield** | share of prompts that produce a usable pair |
| **audit** | reading a random sample by hand |