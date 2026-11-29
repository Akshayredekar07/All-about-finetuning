# **05 – Trainer and Fine-Tuning**

This note covers the Hugging Face `Trainer`: what one training step does, the `TrainingArguments` that matter, data collators, metrics, callbacks, a full fine-tuning example, `Seq2SeqTrainer`, resuming, and pushing to the Hub.

`Trainer(processing_class=...)` replaces `tokenizer=`; `eval_strategy` replaces `evaluation_strategy`; `warmup_steps` accepts a float below 1 as a ratio, so `warmup_ratio` should not be used; `torch_dtype` is `dtype`. `logging_dir` was reported removed (TensorBoard output location is then set by the `TENSORBOARD_LOGGING_DIR` environment variable). Argument names move between releases, so run `TrainingArguments` once in lab 11 and read any deprecation warning it prints. The step arithmetic was run in Python.

## **What you will learn**

- The training loop the Trainer runs, so you know what each setting changes
- Worked step, batch, and warmup numbers
- `TrainingArguments`, grouped by purpose
- Data collators, `compute_metrics`, callbacks
- A full IMDB sentiment fine-tune with the correct fp16 or bf16 choice
- `Seq2SeqTrainer`, resume, push to Hub, and reload

---

## **Installation**

```bash
pip install -U transformers datasets accelerate evaluate scikit-learn
```

Run the shared setup cell from note 01 first. It defines `OUT`, `RESULTS`, `BF16`, and `FP16`.

---

## **1. What a training step does**

The Trainer wraps this loop:

```
for epoch:
    for batch in dataloader:
        loss = model(**batch).loss        # forward
        loss.backward()                   # gradients      (repeated for gradient accumulation)
        clip gradients to max_grad_norm
        optimizer.step()                  # update weights
        scheduler.step()                  # change learning rate
        optimizer.zero_grad()
    evaluate, save, log as scheduled
```

Plain PyTorch equivalent, so there is no mystery:

```python
import torch
from torch.optim import AdamW

optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
model.train()
for batch in train_loader:                       # batches already padded and on the device
    out = model(**batch)                         # batch includes "labels"
    out.loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()
```

The Trainer adds device handling, mixed precision, accumulation, schedulers, evaluation, checkpoints, logging, and resume.

---

## **2. Worked numbers**

IMDB has 25,000 training examples. Settings: `per_device_train_batch_size=16`, `gradient_accumulation_steps=2`, 1 GPU, 3 epochs, `warmup_steps=0.1`.

$$\text{effective batch}=16\times 2\times 1=32$$

$$\text{optimizer steps per epoch}=\lceil 25000/32\rceil = 782,\qquad \text{total}=3\times 782=2346$$

$$\text{warmup steps}=0.1\times 2346\approx 235$$

During warmup the learning rate rises linearly from 0 to `learning_rate`; then (linear schedule) it decays to 0 at step 2346. At step 100 of a 235-step warmup with `lr=2e-5`, the rate is `2e-5 × 100/235 ≈ 8.5e-6`.

Rule: `effective batch = per_device_batch × accumulation × number of GPUs`. If you halve the per-device batch to fit memory, double the accumulation and training is nearly equivalent.

A float `warmup_steps` below 1 is a fraction of total steps. This replaces `warmup_ratio`, which should no longer be used.

---

## **3. `TrainingArguments`**

```python
from transformers import TrainingArguments

args = TrainingArguments(
    output_dir=str(OUT / "imdb-distilbert"),
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    gradient_accumulation_steps=2,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=0.1,
    lr_scheduler_type="linear",
    bf16=BF16,                       # from the setup cell
    fp16=FP16,                       # a T4 has no bf16, so it uses fp16
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    logging_steps=50,
    report_to="none",                # or "tensorboard" / "wandb"
    seed=42,
)
```

### **Grouped reference**

**Schedule and optimization**

| Argument | Meaning | Typical |
|---|---|---|
| `num_train_epochs` | passes over the data | 2 to 5 for fine-tuning |
| `max_steps` | stop after N steps; overrides epochs when above 0 | smoke tests |
| `learning_rate` | peak rate | 2e-5 (BERT-size), 1e-4 to 2e-4 (LoRA) |
| `weight_decay` | AdamW decay | 0.01 |
| `warmup_steps` | int steps, or a float below 1 as a ratio | 0.03 to 0.1 |
| `lr_scheduler_type` | `linear`, `cosine`, `constant`, ... | linear or cosine |
| `max_grad_norm` | gradient clipping | 1.0 |
| `optim` | `adamw_torch`, `adamw_8bit`, ... | `adamw_torch` |

**Batching and memory**

| Argument | Meaning |
|---|---|
| `per_device_train_batch_size` | examples per forward pass per GPU |
| `gradient_accumulation_steps` | batches summed before one update |
| `gradient_checkpointing` | recompute activations to save memory, costs about 20 to 30% more time |
| `group_by_length` | batch similar lengths to waste less padding |
| `dataloader_num_workers` | data loading processes; use 0 on Windows if workers hang |

**Precision**

| Argument | Notes |
|---|---|
| `bf16=True` | needs an Ampere or newer GPU. Preferred |
| `fp16=True` | works on older GPUs such as the T4, uses loss scaling |
| both `False` | float32 (slow, safe) |

Setting `bf16=True` on a T4 errors out. Pick by `torch.cuda.is_bf16_supported()`, as the setup cell does. Never set both.

**Evaluation, saving, logging**

| Argument | Meaning |
|---|---|
| `eval_strategy` | `"no"`, `"steps"`, `"epoch"` (renamed from `evaluation_strategy`) |
| `eval_steps`, `save_steps`, `logging_steps` | used when the strategy is `"steps"` |
| `save_strategy` | must match `eval_strategy` when `load_best_model_at_end=True` |
| `save_total_limit` | keep only the newest N checkpoints (checkpoints are large) |
| `load_best_model_at_end` | restore the best checkpoint when training finishes |
| `metric_for_best_model` | key from `compute_metrics`, for example `"f1"`; `"loss"` by default |
| `report_to` | `"none"`, `"tensorboard"`, `"wandb"` |
| `push_to_hub`, `hub_model_id`, `hub_token` | upload on save |
| `seed` | reproducibility |

**Removed or renamed**

| Old | Now |
|---|---|
| `Trainer(tokenizer=...)` | `Trainer(processing_class=...)` |
| `evaluation_strategy` | `eval_strategy` |
| `warmup_ratio` | `warmup_steps` as a float below 1 |
| `torch_dtype` (model loading) | `dtype` |
| `logging_dir` | env var `TENSORBOARD_LOGGING_DIR` (verify on your version) |
| `use_cpu`, `no_cuda` | follow the current docs; lab 11 prints deprecation warnings |

---

## **4. Data preparation and collators**

### **Tokenize without padding, pad per batch**

Padding the whole dataset to one length wastes compute. Tokenize with truncation only, then let a collator pad each batch to its own longest example.

```python
from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

name = "distilbert/distilbert-base-uncased"
tok  = AutoTokenizer.from_pretrained(name)

raw = load_dataset("stanfordnlp/imdb")                       # train / test / unsupervised
raw["train"] = raw["train"].shuffle(seed=42).select(range(2000))   # small subset for speed
raw["test"]  = raw["test"].shuffle(seed=42).select(range(500))

def tokenize(batch):
    return tok(batch["text"], truncation=True, max_length=256)

ds = raw.map(tokenize, batched=True, remove_columns=["text"])
ds = ds.rename_column("label", "labels")                     # the model reads "labels"
collator = DataCollatorWithPadding(tokenizer=tok)
```

Subset sizes keep the lab fast. Remove the `select` lines for a real run.

### **Collators**

| Collator | Use |
|---|---|
| `DataCollatorWithPadding` | classification, pads each batch dynamically |
| `DataCollatorForTokenClassification` | pads labels with `-100` too |
| `DataCollatorForSeq2Seq` | pads inputs and labels for encoder-decoder |
| `DataCollatorForLanguageModeling(mlm=False)` | causal LM, labels copy the inputs |
| `DataCollatorForLanguageModeling(mlm=True, mlm_probability=0.15)` | masked LM |

The label value `-100` is ignored by the cross-entropy loss, which is how padding and non-first sub-tokens are excluded.

---

## **5. Metrics**

```python
import numpy as np
import evaluate

accuracy = evaluate.load("accuracy")
f1       = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred                    # numpy arrays
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
        "f1":       f1.compute(predictions=preds, references=labels)["f1"],
    }
```

The returned keys appear as `eval_accuracy` and `eval_f1`. `metric_for_best_model="f1"` refers to the key without the `eval_` prefix.

By hand, to check the library: with predictions `[1,0,1,1]` and labels `[1,0,0,1]`, accuracy is 3/4 = 0.75; for the positive class TP = 2, FP = 1, FN = 0, so precision = 2/3, recall = 1, F1 = 2 × (2/3 × 1)/(2/3 + 1) = 0.8.

If `evaluate` is unavailable offline, `sklearn.metrics.accuracy_score` and `f1_score` give the same numbers. More metrics are in note 07.

---

## **6. A full run: IMDB sentiment**

```python
from transformers import AutoModelForSequenceClassification, Trainer

model = AutoModelForSequenceClassification.from_pretrained(
    name,
    num_labels=2,
    id2label={0: "NEGATIVE", 1: "POSITIVE"},
    label2id={"NEGATIVE": 0, "POSITIVE": 1},
)

trainer = Trainer(
    model=model,
    args=args,                          # section 3
    train_dataset=ds["train"],
    eval_dataset=ds["test"],
    processing_class=tok,               # not tokenizer=
    data_collator=collator,
    compute_metrics=compute_metrics,
)

trainer.train()
print(trainer.evaluate())
```

The classification head is new, so the "Some weights were not initialized" warning is expected.

### **Always check before a long run**

```python
trainer.args.per_device_train_batch_size        # what you actually set
print(args.warmup_steps, args.bf16, args.fp16)  # catches a wrong precision
```

Run a smoke test first: `max_steps=20`, a tiny subset, then confirm the loss moves from about 0.69 (random guess for two classes, since `-ln(0.5)=0.693`) downward. A first loss far from 0.69 on a balanced binary task means a bug in labels or data.

### **Predict and save**

```python
pred = trainer.predict(ds["test"])
pred.predictions.shape, pred.label_ids.shape, pred.metrics

trainer.save_model(str(OUT / "imdb-distilbert-final"))     # model + config; with processing_class also the tokenizer
```

Reload and use it:

```python
from transformers import pipeline
clf = pipeline("text-classification", model=str(OUT / "imdb-distilbert-final"))
clf("A wonderful film with a great cast.")
```

---

## **7. Callbacks**

```python
from transformers import EarlyStoppingCallback, TrainerCallback

trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=2))
```

Early stopping needs `load_best_model_at_end=True`, `metric_for_best_model`, and matching `eval_strategy` and `save_strategy`. Without them it raises an error.

A custom callback:

```python
class PrintLossCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            print(f"step {state.global_step}: loss {logs['loss']:.4f}")

trainer.add_callback(PrintLossCallback())
```

Other hooks: `on_train_begin`, `on_step_end`, `on_evaluate`, `on_save`, `on_train_end`.

### **Custom loss (class weights)**

```python
import torch
import torch.nn as nn

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        weights = torch.tensor([1.0, 3.0], device=outputs.logits.device)
        loss = nn.CrossEntropyLoss(weight=weights)(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss
```

Keep `**kwargs`: newer versions pass extra arguments such as `num_items_in_batch`.

---

## **8. Seq2SeqTrainer**

For encoder-decoder models (T5, BART), and for evaluating with generated text:

```python
from transformers import (AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

args = Seq2SeqTrainingArguments(
    output_dir=str(OUT / "t5-small-run"),
    predict_with_generate=True,         # evaluate by generating, not by teacher forcing
    generation_max_length=64,
    eval_strategy="epoch",
    per_device_train_batch_size=8,
    num_train_epochs=1,
    bf16=BF16, fp16=FP16,
    report_to="none",
)
trainer = Seq2SeqTrainer(
    model=AutoModelForSeq2SeqLM.from_pretrained("google-t5/t5-small"),
    args=args,
    train_dataset=train_ds, eval_dataset=eval_ds,
    processing_class=tok,
    data_collator=DataCollatorForSeq2Seq(tok, model=None),
    compute_metrics=compute_metrics,
)
```

Summarization and translation are no longer pipeline tasks (note 01), but fine-tuning a seq2seq model for them with this trainer is unchanged. For metrics on generated text (ROUGE, BLEU), see note 07.

---

## **9. Resume, push, reload**

```python
trainer.train(resume_from_checkpoint=True)               # latest checkpoint in output_dir
trainer.train(resume_from_checkpoint=str(OUT / "imdb-distilbert/checkpoint-500"))

trainer.push_to_hub(commit_message="IMDB fine-tune")     # needs a write token (Stage 00 note 01)
```

A checkpoint folder holds the weights, optimizer state, scheduler, and random states, so it is several times larger than the final model. Keep `save_total_limit` small and keep everything under `outputs/`.

---

## **10. Logging**

```python
trainer.state.log_history          # list of dicts: loss, learning_rate, eval_* per log point

import pandas as pd
logs = pd.DataFrame(trainer.state.log_history)
logs[["step", "loss"]].dropna().plot(x="step", y="loss")
```

Save the final metrics table to `../results/trainer_imdb.md` (committed), not to `outputs/`.

---

## **Pitfalls**

| Symptom | Cause | Fix |
|---|---|---|
| `TypeError: unexpected keyword 'tokenizer'` | old argument | `processing_class=tok` |
| `unexpected keyword 'evaluation_strategy'` | renamed | `eval_strategy` |
| bf16 error on a Colab T4 | no bf16 hardware | `fp16=True`; use `BF16`/`FP16` from the setup cell |
| `load_best_model_at_end` error | save and eval strategies differ | make them equal |
| `KeyError: 'f1'` for best metric | key name wrong | use the key without `eval_` |
| loss is `nan` | fp16 overflow or too high a learning rate | lower the rate, try bf16 or fp32 |
| first loss far from 0.69 on balanced binary | wrong labels or label column not named `labels` | rename column, check the data |
| CUDA out of memory | batch too large | halve batch, double accumulation; `gradient_checkpointing=True`; shorter `max_length` |
| model ignores your text columns | extra columns passed to the model | `remove_columns=[...]` after tokenizing |
| disk fills with checkpoints | no limit | `save_total_limit=2` |
| hangs on Windows | dataloader workers | `dataloader_num_workers=0` |
| accuracy high, F1 low | class imbalance | check class counts, use F1 or a weighted loss |

---

## **Lab map**

| Lab | Covers | Old notebook |
|---|---|---|
| `11_trainer_fine_tuning` | plain PyTorch loop, the step arithmetic above, a 20-step smoke test, IMDB DistilBERT fine-tune with `processing_class`, metrics, early stopping, predict, save and reload with a pipeline, optional Seq2SeqTrainer on T5-small | `13-transformer-trainer` |

Result to save: `02_core_stack/results/trainer_imdb.md` with the config, loss curve numbers, accuracy, F1, runtime, and the GPU used.