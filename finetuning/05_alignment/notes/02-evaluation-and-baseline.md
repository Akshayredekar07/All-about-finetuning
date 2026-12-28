# **Evaluation and Baseline**

*Stage 05 Alignment and Post-Training, note 02 of 10. Every later claim says "this model is better than that one". This note builds the test set, the scorer and the statistics that make such a claim checkable, before any training.*

---

## **1. The Running Example: Scoring Six Answers**

Priya's request and the gold call, from note 01:

```text
User: Book a cab for Tanvi to Pune airport at 6 am on 3 January 2027.
Gold: book_cab(rider="Tanvi", destination="Pune airport", pickup_time="2027-01-03T06:00")
```

| id | answer | scorer label |
|---|---|---|
| r1 | exact call | `correct` |
| r2 | time `T18:00` | `wrong_arguments` |
| r3 | `book_taxi` | `wrong_function_or_count` |
| r4 | "Sure, I will book it." | `no_call` |
| r5 | `</function>` missing | `unparsable` |
| r6 | `Pune International Airport` | `wrong_arguments` (the scorer is too strict here) |

```mermaid
flowchart LR
    D["Split data"] --> S["Build and test scorer"]
    S --> B["Run baseline"]
    B --> E["Error analysis"]
    E --> T["Freeze the regression table"]
```

**What you will learn**

1. How to split data so that results can be trusted.
2. How to parse and score tool calls and math answers.
3. How to tell a real improvement from noise, and how many test rows that needs.

---

## **2. Data Splits**

### **2.1 The definition in plain words, then formal**

**Plain words.** Training rows teach the model, validation rows help you choose settings, and test rows are opened only to report a result.

**Formal.** Train, validation and test sets are disjoint. To prevent leakage, split by **group**: here the group is the set of tools offered in a row, and each group goes to exactly one split.

| split | source | used for | look often? |
|---|---|---|---|
| train | xlam-function-calling-60k | SFT, DPO pairs, GRPO prompts | yes |
| validation | 2,000 rows held out of xlam | choosing settings | yes |
| locked test | 2,000 rows held out of xlam | one final comparison per method | no |
| external | BFCL | unseen tools | no |
| math | GSM8K train and test | variant experiments | test: no |

**Facts about xlam.** It is gated, so accept its conditions on Hugging Face and log in. It is synthetic: the authors report a correct rate above 95% on 600 samples checked by people, so some gold labels are wrong. `query`, `tools` and `answers` are stored as JSON strings.

**Beginner trap.** Splitting by row. Rows with the same tools then appear on both sides. Grouping by tool set reduces this, but single tools can still be shared, which is why BFCL is also needed.

### **2.2 File: `labs/01_baseline/data.py`**

```python
# Concept: deterministic group split by hashing the tool set
# Variables: row = one record; key = sorted tool names; bucket = 0 to 99
# Logic: hash the key; the bucket decides the split
# Preconditions: row["tools"] is a JSON string holding a list of tools
# Time: O(characters)  Space: O(characters in one row)
# Dry run: {book_cab} -> hash -> bucket -> "train"
import hashlib
import json

def split_of(row, val_pct=4, test_pct=4):
    key = "|".join(sorted(t["name"] for t in json.loads(row["tools"])))
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    if bucket < val_pct:
        return "validation"
    if bucket < val_pct + test_pct:
        return "test"
    return "train"

# Concept: schema conversion from xlam to JSON Schema
# Variables: props = parameter schemas; required = mandatory names
# Logic: map Python type names to JSON type names
# Preconditions: tool has name, description and parameters
# Time: O(parameters)  Space: O(parameters)
# Dry run: "int, optional" -> "integer", not required
TYPE_MAP = {"str": "string", "int": "integer", "float": "number",
            "bool": "boolean", "list": "array", "dict": "object"}

def to_json_schema(tool):
    props, required = {}, []
    for name, spec in tool["parameters"].items():
        raw = str(spec.get("type", "str")).lower()
        base = raw.split(",")[0].split("[")[0].strip()
        props[name] = {"type": TYPE_MAP.get(base, "string"),
                       "description": spec.get("description", "")}
        if spec.get("required", "optional" not in raw):
            required.append(name)
    return {"type": "function", "function": {
        "name": tool["name"], "description": tool["description"],
        "parameters": {"type": "object", "properties": props, "required": required}}}
```

Unknown type names fall back to `string`. Count how often that happens.

---

## **3. The Tool-Call Scorer**

### **3.1 Matching rules**

**Plain words.** Right function, right arguments, and nothing missing or extra.

**Formal.** Each call is turned into a **canonical string** (one standard spelling). A response is correct when its sorted list of canonical strings equals the gold list.

1. Function and parameter names match exactly.
2. Parallel calls may be in any order.
3. Strings ignore letter case and repeated spaces.
4. `5` equals `5.0`, but `True` does not equal `1`.
5. List order matters.

### **3.2 File: `common/verifiers/tool_call.py`**

Qwen3.5 writes calls as tags, and every value arrives as text, so the parser needs the parameter types.

```python
# Concept: parse, canonicalise, compare as sorted multisets
# Variables: tools = JSON Schema tools; gold = xlam answers; text = output
# Logic: read tags -> convert types -> canonical strings -> compare
# Preconditions: Qwen3.5 tool-call format
# Time: O(n + c log c) for length n and c calls  Space: O(n)
# Dry run: "<parameter=n>\n5" -> "5" -> 5 -> 5.0 -> match
import json
import re

CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)

def convert(raw, json_type):
    if json_type == "string":
        return raw
    if json_type == "boolean" and raw.strip().lower() in ("true", "false"):
        return raw.strip().lower() == "true"
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw

def parse_calls(text, tools):
    types = {t["function"]["name"]: {k: v["type"] for k, v in
             t["function"]["parameters"]["properties"].items()} for t in tools}
    calls = []
    for name, body in CALL_RE.findall(text):
        name = name.strip()
        args = {k.strip(): convert(v, types.get(name, {}).get(k.strip(), "string"))
                for k, v in PARAM_RE.findall(body)}
        calls.append({"name": name, "arguments": args})
    return calls

def canonical(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    if isinstance(value, list):
        return [canonical(v) for v in value]
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    return value

def keys_of(calls):
    return sorted(json.dumps([c["name"], canonical(c["arguments"])], sort_keys=True)
                  for c in calls)

def classify(text, gold, tools):
    calls = parse_calls(text, tools)
    if not calls:
        return "unparsable" if "<tool_call>" in text else "no_call"
    if sorted(c["name"] for c in calls) != sorted(c["name"] for c in gold):
        return "wrong_function_or_count"
    return "correct" if keys_of(calls) == keys_of(gold) else "wrong_arguments"
```

**Beginner trap.** Quoting your strict score next to published BFCL numbers. BFCL accepts several values per argument and normalises differently. Use the official `bfcl_eval` code for BFCL.

### **3.3 File: `common/verifiers/math_answer.py`**

```python
# Concept: final-answer extraction
# Variables: text = output or GSM8K solution
# Logic: prefer the text after "####", then take the last number
# Preconditions: numeric answer
# Time: O(n)  Space: O(n)
# Dry run: "pays 1,200 so change is 65" -> [1200, 65] -> 65.0
import re

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

def final_number(text):
    found = NUM_RE.findall(text.split("####")[-1].replace(",", ""))
    return float(found[-1]) if found else None

def math_correct(prediction, solution):
    p, g = final_number(prediction), final_number(solution)
    return p is not None and g is not None and abs(p - g) < 1e-6
```

---

## **4. Math Notation, Explained Step by Step**

### **4.1 Notation table**

| symbol | meaning | in the example |
|---|---|---|
| $n$ | number of test rows | 6 |
| $p$ | accuracy | 1/6 |
| $b$ | rows the new model gained | 40 |
| $c$ | rows the new model lost | 18 |
| $m = b + c$ | rows that changed | 58 |
| $\delta = (b - c)/n$ | accuracy gain | 0.044 |
| $d = m/n$ | share of changed rows | 0.116 |

### **4.2 The metrics**

| metric | definition | on r1 to r6 |
|---|---|---|
| exact accuracy | share `correct` | 1/6 = 16.7% |
| parse rate | share with a parsable call | 4/6 = 66.7% |
| function accuracy | `correct` plus `wrong_arguments` | 3/6 = 50.0% |

Also record **no-call accuracy** (irrelevant requests answered without a call) and **mean output tokens**.

**Check for this trap.** Count xlam rows with an empty `answers` list. If there are almost none, training on xlam can teach the model to always call a tool. BFCL relevance categories expose this.

### **4.3 How uncertain is one accuracy?**

$$\text{SE} = \sqrt{\frac{p(1-p)}{n}} \qquad \text{95\% interval} \approx p \pm 1.96\,\text{SE}$$

**Worked example.** $p = 0.6$, $n = 2000$:

$$\text{SE} = \sqrt{\frac{0.24}{2000}} = 0.01095 \qquad \boxed{0.6 \pm 0.0215}$$

### **4.4 McNemar's exact test**

**What it says.** Both models answer the same rows. Only rows where they disagree carry information. If neither model were better, each changed row would be a gain or a loss with probability one half.

$$p\text{-value} = \min\left(1,\; 2 \sum_{k=0}^{\min(b,c)} \binom{m}{k} \left(\tfrac{1}{2}\right)^{m}\right)$$

**Small example by hand.** $b = 8$, $c = 2$, $m = 10$:

$$\begin{aligned}
\sum_{k=0}^{2}\binom{10}{k} &= 1 + 10 + 45 = 56 \\[6pt]
p &= 2 \times \frac{56}{1024} = \boxed{0.109}
\end{aligned}$$

Four times as many gains as losses, and still weak evidence, because only 10 rows changed.

**Larger example.** $n = 500$, $b = 40$, $c = 18$:

| quantity | value |
|---|---|
| gain $\delta$ | $22/500 = 0.044$ |
| 95% interval | 0.014 to 0.074 |
| p-value | 0.005 |

The interval is $\delta \pm 1.96\sqrt{m - (b-c)^2/n}\,/\,n$.

### **4.5 How many rows do you need?**

For a two-sided 5% test with 80% power (an 80% chance of detecting a real gain):

$$n \approx \frac{\big(1.96\sqrt{d} + 0.84\sqrt{d - \delta^2}\big)^2}{\delta^2}$$

| changed share $d$ | gain to detect $\delta$ | rows needed |
|---|---|---|
| 0.12 | 0.04 | about 586 |
| 0.12 | 0.02 | about 2,350 |

Halving the gain needs about four times the rows. These are approximations.

### **4.6 File: `common/evals/paired_eval.py`**

```python
# Concept: McNemar exact test with a paired interval
# Variables: old, new = lists of bools for the same rows in the same order
# Logic: count gains b and losses c; two-sided binomial test at 0.5
# Preconditions: equal non-zero length
# Time: O(n + (b+c)^2) with exact integers  Space: O(b+c)
# Dry run: b=8, c=2 -> 112/1024 -> 0.109
from math import comb, sqrt

def paired_report(old, new):
    n = len(old)
    assert n == len(new) and n > 0
    b = sum((not o) and w for o, w in zip(old, new))
    c = sum(o and (not w) for o, w in zip(old, new))
    m = b + c
    tail = sum(comb(m, k) for k in range(min(b, c) + 1)) / 2 ** m
    diff = (b - c) / n
    half = 1.96 * sqrt(max(m - (b - c) ** 2 / n, 0)) / n
    return {"gained": b, "lost": c, "diff": diff,
            "ci95": (diff - half, diff + half), "p": min(1.0, 2 * tail)}
```

---

## **5. Running the Baseline on GPU**

### **5.1 File: `labs/01_baseline/evaluate.py`**

The published `Qwen3.5-0.8B` is already post-trained, so this baseline is an instruction-tuned model. **This script has not been run here.** Try 8 rows first.

```python
# Concept: batched greedy evaluation
# Variables: rows = validation records; bs = batch size
# Logic: build prompts, generate, classify, save every output
# Preconditions: HF login; data.py and tool_call.py are importable
# Time: O(N * new tokens)  Space: O(bs * sequence length)
# Dry run: row -> prompt -> output -> "wrong_arguments" -> JSONL line
import json
from collections import Counter

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from data import split_of, to_json_schema
from tool_call import classify

MODEL = "Qwen/Qwen3.5-0.8B"
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="auto").eval()

data = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
rows = data.filter(lambda r: split_of(r) == "validation").shuffle(seed=42)
rows = rows.select(range(min(2000, len(rows))))

counts, bs = Counter(), 8
with open("baseline_val.jsonl", "w", encoding="utf-8") as out:
    for start in tqdm(range(0, len(rows), bs)):
        batch = [rows[i] for i in range(start, min(start + bs, len(rows)))]
        tools = [[to_json_schema(t) for t in json.loads(r["tools"])] for r in batch]
        prompts = [tok.apply_chat_template([{"role": "user", "content": r["query"]}],
                   tools=t, tokenize=False, add_generation_prompt=True)
                   for r, t in zip(batch, tools)]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=512, do_sample=False)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t, text in zip(batch, tools, texts):
            label = classify(text, json.loads(r["answers"]), t)
            counts[label] += 1
            out.write(json.dumps({"id": r["id"], "label": label, "output": text}) + "\n")

print("accuracy", counts["correct"] / len(rows))
print("labels", dict(counts))
```

Put `tool_call.py` on the import path, for example by installing `common/` as a package. Record the model revision, library versions and seed with the result.

### **5.2 Regression table**

Set the limits before training, so that results cannot move them. The limits are project choices.

| check | baseline | SFT | DPO | GRPO | limit |
|---|---|---|---|---|---|
| xlam exact accuracy | | | | | must rise |
| BFCL non-live | | | | | no drop |
| no-call accuracy | | | | | no drop |
| GSM8K accuracy | | | | | drop under 3 points |
| parse rate | | | | | at least 95% |
| mean output tokens | | | | | explain a rise over 20% |

### **5.3 Lab 01 tasks**

1. Accept the xlam conditions and log in.
2. Save the validation and test row ids.
3. Write unit tests for both scorers from r1 to r6, a wrong type and a reordered parallel call.
4. Run 8 rows, read the raw output, then run the full validation set.
5. Read 50 failures and group them by cause. Count how many strict rejections were really correct.
6. Fill the baseline column.

**Done when:** a rerun gives the same numbers and the failure groups are written down.

---

## **6. Pitfalls and Limits**

1. **Tuning on the locked test set.** It then becomes a validation set.
2. **Changing the scorer between models.** Rescore all saved outputs after any fix.
3. **Right padding during batched generation.**
4. **Reporting only net accuracy.** 100 gained and 90 lost is a large change in behaviour.
5. **Trusting every gold label.** xlam is synthetic.
6. **Running many comparisons.** With many tries, one small p-value can appear by luck.

**Debugging checklist.** Did I read raw outputs? Does the gold call, rendered as text, score `correct`? How many rows hit the token limit? Are the row ids identical between the two models?

---

## **7. Self-Test With Answers**

**Q1.** Why split by tool set?

**Q2.** $b = 30$, $c = 30$. What changed?

**Q3.** $b = 5$, $c = 0$. Find the p-value.

**Answers.**

**A1.** Rows that share a tool set would otherwise leak across splits.

**A2.** Accuracy is unchanged, but 60 answers flipped.

**A3.** $2 \times 1/32 =$ $\boxed{0.0625}$. Five gains and no losses is still not below 0.05.

**Next:** note 03, Preference Data.

---

## **8. Sources and Verification**

- xlam dataset card: https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k
- APIGen paper: https://arxiv.org/abs/2406.18518
- BFCL evaluation rules: https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard
- BFCL code: https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
- Qwen3.5-0.8B model card: https://huggingface.co/Qwen/Qwen3.5-0.8B

**Verification note.** The split, schema, scorer and paired-test code ran on small hand-made inputs, and the numbers in section 4 were reproduced by script. `evaluate.py` was only syntax checked.

## **Appendix. Glossary**

| term | meaning |
|---|---|
| **leakage** | test information reaching training |
| **baseline** | the score before your change |
| **canonical string** | one standard spelling of a call, used for comparison |
| **power** | the chance that a test detects a real effect |