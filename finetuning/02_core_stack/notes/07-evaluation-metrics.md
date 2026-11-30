# **07 – Evaluation Metrics**

How to measure a model: classification metrics, token-level metrics, text-generation metrics (BLEU, ROUGE, perplexity), and how to read them honestly.

Lab: `13_evaluation_metrics`. Read notes 05 and 06 first.


## **What you will learn**

- Accuracy, precision, recall, F1 (macro, micro, weighted) with worked numbers
- Metrics for NER, QA, and generation
- Perplexity, BLEU, ROUGE intuition
- Common ways metrics lie, and how to report results

---

## **Installation**

```bash
pip install -U evaluate scikit-learn rouge-score sacrebleu seqeval
```

---

## **1. Classification**

Confusion counts for the positive class, 100 examples:

| | Predicted positive | Predicted negative |
|---|---|---|
| Actually positive | TP = 40 | FN = 10 |
| Actually negative | FP = 20 | TN = 30 |

| Metric | Formula | Value |
|---|---|---|
| Accuracy | (TP + TN) / total | 70 / 100 = 0.70 |
| Precision | TP / (TP + FP) | 40 / 60 = 0.667 |
| Recall | TP / (TP + FN) | 40 / 50 = 0.80 |
| F1 | 2PR / (P + R) | 2 × 0.667 × 0.80 / 1.467 = 0.727 |

Complete function, used to check the library:

```python
def classification_report_by_hand(preds, labels, positive=1):
    """Accuracy, precision, recall, F1 for one positive class."""
    tp = sum(1 for p, y in zip(preds, labels) if p == positive and y == positive)
    fp = sum(1 for p, y in zip(preds, labels) if p == positive and y != positive)
    fn = sum(1 for p, y in zip(preds, labels) if p != positive and y == positive)
    correct = sum(1 for p, y in zip(preds, labels) if p == y)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall    = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": correct / len(labels), "precision": precision, "recall": recall, "f1": f1}
```

### **Averaging for several classes**

| Average | How | When |
|---|---|---|
| macro | mean of per-class F1, classes weigh equally | rare classes matter |
| micro | pool all TP, FP, FN, then compute | equals accuracy for single-label problems |
| weighted | per-class F1 weighted by class size | report alongside macro |

Worked: class A F1 = 0.9 (900 examples), class B F1 = 0.5 (100 examples). Macro = 0.70. Weighted = (0.9 × 900 + 0.5 × 100) / 1000 = 0.86. The gap shows how the rare class is hidden by weighting.

**Imbalance trap.** With 95% negatives, a model that always says negative scores 0.95 accuracy and 0 recall. Always check class counts and F1.

```python
import evaluate
acc = evaluate.load("accuracy")
f1  = evaluate.load("f1")
acc.compute(predictions=[1, 0, 1, 1], references=[1, 0, 0, 1])      # 0.75
f1.compute(predictions=[1, 0, 1, 1], references=[1, 0, 0, 1])       # 0.8
f1.compute(predictions=preds, references=refs, average="macro")
```

---

## **2. Token classification (NER)**

Evaluate **entities**, not tokens. An entity counts as correct only if type and full span match.

```python
seqeval = evaluate.load("seqeval")
seqeval.compute(
    predictions=[["B-PER", "I-PER", "O"]],
    references=[["B-PER", "I-PER", "O"]],
)     # overall_precision, overall_recall, overall_f1, overall_accuracy, per-type scores
```

Drop the `-100` positions before calling (non-first sub-tokens and padding; note 05).

---

## **3. Question answering**

| Metric | Meaning |
|---|---|
| Exact match | prediction equals an answer after lowercasing and removing punctuation and articles |
| Token F1 | overlap of tokens between prediction and answer |

Worked: truth `the Eiffel Tower`, prediction `Eiffel Tower in Paris`. After normalizing, truth tokens = {eiffel, tower}, prediction = {eiffel, tower, in, paris}. Overlap 2, precision 2/4 = 0.5, recall 2/2 = 1.0, F1 = 0.667. Exact match = 0.

---

## **4. Generation metrics**

### **Perplexity**

`PPL = exp(mean NLL per token)`. See note 06 for a worked example. Compare models only on the **same tokenizer and same text**, since tokens differ between tokenizers.

For long text use a sliding window with a stride so each token has enough context:

```python
def dataset_perplexity(model, tok, text, window=512, stride=256):
    """Sliding-window perplexity. Only tokens new to each window are scored."""
    ids = tok(text, return_tensors="pt")["input_ids"].to(model.device)
    total_nll, total_tokens, prev_end = 0.0, 0, 0
    for begin in range(0, ids.size(1), stride):
        end = min(begin + window, ids.size(1))
        target_len = end - prev_end                    # tokens not scored yet
        chunk = ids[:, begin:end]
        labels = chunk.clone()
        labels[:, :-target_len] = -100                 # context only, not scored
        with torch.no_grad():
            loss = model(chunk, labels=labels).loss
        total_nll += float(loss) * target_len
        total_tokens += target_len
        prev_end = end
        if end == ids.size(1):
            break
    return math.exp(total_nll / total_tokens)
```

(`import math, torch` first. The loss averages over the scored tokens, shifted by one internally, so the count is approximate by one token per window; fine for comparison.)

### **BLEU and ROUGE**

| Metric | Measures | Used for |
|---|---|---|
| BLEU | n-gram **precision** of the output against references, with a brevity penalty | translation |
| ROUGE-1 / ROUGE-2 | unigram or bigram **recall** against the reference | summarization |
| ROUGE-L | longest common subsequence | summarization |
| BERTScore | embedding similarity | meaning-level comparison |

Worked unigram case: reference `the cat sat on the mat` (6 tokens), output `the cat on the mat` (5 tokens). Matched unigrams = 5 (the ×2, cat, on, mat). ROUGE-1 precision 5/5 = 1.0, recall 5/6 = 0.833, F1 = 0.909.

```python
rouge = evaluate.load("rouge")
rouge.compute(predictions=["the cat on the mat"], references=["the cat sat on the mat"])
sacrebleu = evaluate.load("sacrebleu")
sacrebleu.compute(predictions=["the cat sat"], references=[["the cat sat on the mat"]])
```

These metrics reward word overlap, not truth or style. Two correct paraphrases can score low.

---

## **5. Evaluating a chat model**

Overlap metrics do not work well for open answers. Options, in order of cost: exact checks on tasks with one right answer (math, multiple choice, JSON validity), a held-out set graded by rules, human review of a sample, and a judge model with a written rubric (with known biases toward long answers). Harnesses for the standard benchmarks are note 08.

---

## **6. Reporting honestly**

| Habit | Why |
|---|---|
| report test size and seed | a 500-example difference of 1 point is noise |
| show the baseline (zero-shot or majority class) | a number means nothing alone |
| use several seeds when you can | spread tells you if a gain is real |
| keep test data out of training and prompt tuning | leakage inflates scores |
| write down metric versions and settings | scores shift with tokenization details |

Rough noise check for accuracy: standard error ≈ sqrt(p(1−p)/n). With p = 0.8 and n = 500 that is sqrt(0.16/500) = 0.018, about 1.8 points. Differences below about 3.6 points (two standard errors) may be noise.

---

## **Pitfalls**

| Symptom | Cause | Fix |
|---|---|---|
| 95% accuracy, useless model | class imbalance | check F1 and counts |
| NER score too high | scored tokens instead of entities | `seqeval` |
| `-100` crashes a metric | labels not filtered | remove ignored positions |
| perplexity not comparable | different tokenizers | same tokenizer, same text |
| ROUGE low on good summaries | different wording | add human review |
| `evaluate.load` fails offline | needs the Hub | cache first or use scikit-learn |

---

## **Lab map**

| Lab | Covers |
|---|---|
| `13_evaluation_metrics` | confusion counts by hand vs library, macro and weighted F1, imbalance demo, seqeval, QA EM and F1, perplexity, ROUGE and BLEU, noise estimate |

Result to save: `results/metrics_checked_by_hand.md`.