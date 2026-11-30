# **07a – Metrics Reference: Definitions, Formulas, and Worked Questions**

A reference companion to note 07. For every metric: what it is, the formula with its notation, when to use it, and a worked question solved **step by step**. All numbers were computed in Python on 2026-11-29.

Lab: `13_evaluation_metrics` should reproduce each worked answer in code.

## **How to read each worked question**

Every question has the same layout:

- **Given:** the data
- **Steps:** one calculation per line
- **Answer:** the final value in bold

---

## **0. Notation used everywhere**

| Symbol | Meaning |
|---|---|
| $N$ | number of examples |
| $y, \hat y$ | true label, predicted label |
| $TP, FP, FN, TN$ | true positive, false positive, false negative, true negative |
| $P, R$ | precision, recall |
| $p_i$ | predicted probability for example $i$ |
| $\mathbf{1}[\cdot]$ | indicator: $1$ if the condition is true, else $0$ |
| $\ln$ | natural log; $\log_2$ gives bits |
| $K$ | number of classes |
| $n, c, k$ | for pass@$k$: samples generated, samples correct, samples allowed |

### **Chooser**

| Task | Main metrics |
|---|---|
| Balanced classification | accuracy, $F_1$ |
| Imbalanced classification | precision, recall, $F_1$, $F_\beta$, MCC, balanced accuracy, PR-AUC |
| Ranking or thresholds | ROC-AUC, PR-AUC (average precision) |
| Probability quality | log loss, Brier score, ECE |
| Multi-class | macro, micro, weighted $F_1$; top-$k$ accuracy; Cohen's kappa |
| Regression | MAE, MSE, RMSE, $R^2$ |
| NER | entity-level precision, recall, F1 |
| Extractive QA | exact match, token F1 |
| Language modelling | cross-entropy, perplexity |
| Translation | BLEU, chrF |
| Summarization | ROUGE-1, ROUGE-2, ROUGE-L |
| Speech recognition | WER, CER |
| Meaning similarity | cosine similarity, BERTScore |
| Code generation | pass@$k$ |
| Retrieval and search | recall@$k$, MRR, nDCG |
| Chat quality | win rate, judge-model scores |
| Model shift | entropy, KL divergence |

---

## **1. Binary classification**

Running confusion matrix ($100$ examples, positive class). It is used in 1.1 to 1.10.

| | Predicted + | Predicted − | Row total |
|---|---|---|---|
| Actual + | $TP = 40$ | $FN = 10$ | $50$ |
| Actual − | $FP = 20$ | $TN = 30$ | $50$ |
| Column total | $60$ | $40$ | $100$ |

### **1.1 Accuracy**

**Definition.** Share of all predictions that are correct.

$$\text{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}$$

**Use** when classes are balanced and errors cost the same. **Avoid** on imbalanced data.

**Q1.** Accuracy of the running matrix?

- Correct predictions: $TP + TN = 40 + 30 = 70$
- Total: $N = 100$
- **Answer: $70 / 100 = 0.70$**

**Q2.** A dataset has 95 negatives and 5 positives. A model always predicts negative. Accuracy?

- Every negative is correct: $95$
- Every positive is wrong: $5$
- **Answer: $95 / 100 = 0.95$**, yet it finds none of the positives. Accuracy alone misleads here.

### **1.2 Precision (positive predictive value)**

**Definition.** Of everything predicted positive, how much was truly positive. "When it says yes, how often is it right?"

$$P=\frac{TP}{TP+FP}$$

**Q.** Precision of the running matrix?

- Predicted positives: $TP + FP = 40 + 20 = 60$
- **Answer: $40 / 60 = 0.667$**

### **1.3 Recall (sensitivity, true positive rate)**

**Definition.** Of all real positives, how many were found. "How many did it catch?"

$$R=\frac{TP}{TP+FN}$$

**Q.** Recall?

- Actual positives: $TP + FN = 40 + 10 = 50$
- **Answer: $40 / 50 = 0.80$**

### **1.4 Specificity (true negative rate)**

**Definition.** Of all real negatives, how many were correctly rejected.

$$\text{Specificity}=\frac{TN}{TN+FP}$$

**Q.** Specificity?

- Actual negatives: $TN + FP = 30 + 20 = 50$
- **Answer: $30 / 50 = 0.60$**

### **1.5 False positive rate**

$$FPR=\frac{FP}{FP+TN}=1-\text{Specificity}$$

**Q.** FPR?

- Calculation: $FP / (FP + TN) = 20 / 50$
- **Answer: $0.40$** (the $x$-axis of the ROC curve)

### **1.6 F1 score**

**Definition.** Harmonic mean of precision and recall. It is low unless both are high.

$$F_1=\frac{2PR}{P+R}=\frac{2\,TP}{2\,TP+FP+FN}$$

**Q.** F1?

- Numerator: $2 \times 0.667 \times 0.80 = 1.0667$
- Denominator: $0.667 + 0.80 = 1.4667$
- Divide: $1.0667 / 1.4667 = 0.727$
- Check using the second form: $2 \times 40 = 80$; $80 + 20 + 10 = 110$; therefore $80 / 110 = 0.727$
- **Answer: $0.727$**

### **1.7 Fβ score**

**Definition.** Generalized F-score; $\beta > 1$ weights recall more, while $\beta < 1$ weights precision more.

$$F_\beta=\frac{(1+\beta^2)\,PR}{\beta^2 P+R}$$

**Q.** $F_2$ and $F_{0.5}$ for the running matrix ($P = 0.667$, $R = 0.80$)?

| | F2 (β = 2) | F0.5 (β = 0.5) |
|---|---|---|
| $(1 + \beta^2)$ | $5$ | $1.25$ |
| numerator $(1 + \beta^2) \times P \times R$ | $5 \times 0.5333 = 2.667$ | $1.25 \times 0.5333 = 0.667$ |
| $\beta^2 \times P$ | $4 \times 0.667 = 2.667$ | $0.25 \times 0.667 = 0.167$ |
| denominator $\beta^2P + R$ | $2.667 + 0.80 = 3.467$ | $0.167 + 0.80 = 0.967$ |
| **Answer** | $2.667 / 3.467 =$ **0.769** | $0.667 / 0.967 =$ **0.690** |

($P \times R = 0.667 \times 0.80 = 0.5333$.) $F_2$ leans toward recall ($0.80$); $F_{0.5}$ leans toward precision ($0.667$).

**When to choose:** a missed real case is costly (disease screening, fraud) → F2. A false alarm is costly (spam filter deleting real mail) → F0.5.

### **1.8 Balanced accuracy**

**Definition.** Mean of recall and specificity, so each class counts equally.

$$\text{BalAcc}=\frac{1}{2}\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right)$$

**Q1.** Running matrix?

- Recall: $0.80$; specificity: $0.60$
- **Answer: $(0.80 + 0.60) / 2 = 0.70$**

**Q2.** The always-negative model (95 negatives, 5 positives)?

- Recall: $0 / 5 = 0$
- Specificity: $95 / 95 = 1.0$
- **Answer: $(0 + 1.0) / 2 = 0.50$**, which exposes the useless model.

### **1.9 Matthews correlation coefficient (MCC)**

**Definition.** Correlation between predictions and truth, from $-1$ (opposite) through $0$ (random) to $+1$ (perfect). Uses all four cells, so it is robust to imbalance.

$$MCC=\frac{TP\cdot TN-FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$$

**Q.** MCC of the running matrix?

- Numerator: $TP \times TN - FP \times FN = 40 \times 30 - 20 \times 10 = 1200 - 200 = 1000$
- Four factors: $(TP+FP)=60$, $(TP+FN)=50$, $(TN+FP)=50$, and $(TN+FN)=40$
- Product: $60 \times 50 \times 50 \times 40 = 6{,}000{,}000$
- Square root: $\sqrt{6{,}000{,}000} = 2449.5$
- **Answer: $1000 / 2449.5 = 0.408$**

### **1.10 Cohen's kappa**

**Definition.** Agreement beyond chance. p_o is the observed agreement, p_e the agreement expected by chance from the class frequencies.

$$\kappa=\frac{p_o-p_e}{1-p_e}$$

**Q.** Kappa of the running matrix?

- Observed agreement: $p_o = \text{accuracy} = 0.70$
- Predicted positive share: $60 / 100 = 0.60$; actual positive share: $50 / 100 = 0.50$
- Chance both say positive: $0.60 \times 0.50 = 0.30$
- Chance both say negative: $0.40 \times 0.50 = 0.20$
- Expected agreement: $p_e = 0.30 + 0.20 = 0.50$
- Substitute: $\kappa = (0.70 - 0.50) / (1 - 0.50) = 0.20 / 0.50$
- **Answer: $0.40$**

Rule of thumb: below $0.2$ poor, $0.4$ to $0.6$ moderate, above $0.8$ strong. Also used for agreement between human raters.

### **1.11 ROC-AUC**

**Definition.** Area under the ROC curve (true positive rate against false positive rate across all thresholds). Equals the probability that a random positive scores higher than a random negative. 0.5 is random, 1.0 is perfect.

$$AUC=\frac{1}{N_+N_-}\sum_{i\in +}\sum_{j\in -}\Big(\mathbf 1[s_i>s_j]+\tfrac12\mathbf 1[s_i=s_j]\Big)$$

**Q.** Positive scores are 0.9, 0.4, 0.8. Negative scores are 0.6, 0.3, 0.5. AUC?

| Positive score | beats $0.6$? | beats $0.3$? | beats $0.5$? | wins |
|---|---|---|---|---|
| 0.9 | yes | yes | yes | 3 |
| 0.4 | no | yes | no | 1 |
| 0.8 | yes | yes | yes | 3 |

- Total pairs: $3 \times 3 = 9$
- Total wins: $3 + 1 + 3 = 7$
- **Answer: $7 / 9 = 0.778$**

### **1.12 PR-AUC and average precision (AP)**

**Definition.** Area under the precision-recall curve. Better than ROC-AUC when positives are rare. Average precision sums precision at each rank where a positive appears, divided by the number of positives.

$$AP=\frac{1}{N_+}\sum_{k:\,\text{item }k\text{ is positive}} \text{Precision@}k$$

**Q.** Same scores, ranked from highest: 0.9(+), 0.8(+), 0.6(−), 0.5(−), 0.4(+), 0.3(−). AP?

| Rank | Item | Positive so far | Precision@rank | Counts? |
|---|---|---|---|---|
| 1 | 0.9 (+) | 1 | 1/1 = 1.0 | yes |
| 2 | 0.8 (+) | 2 | 2/2 = 1.0 | yes |
| 3 | 0.6 (−) | 2 | 2/3 | no |
| 4 | 0.5 (−) | 2 | 2/4 | no |
| 5 | 0.4 (+) | 3 | 3/5 = 0.6 | yes |
| 6 | 0.3 (−) | 3 | 3/6 | no |

- Sum of counted precisions: $1.0 + 1.0 + 0.6 = 2.6$
- Number of positives: $N_+ = 3$
- **Answer: $2.6 / 3 = 0.867$**

### **1.13 Log loss (binary cross-entropy)**

**Definition.** Penalizes confident wrong probabilities heavily. Lower is better; 0 is perfect.

$$\text{LogLoss}=-\frac1N\sum_i\big[y_i\ln p_i+(1-y_i)\ln(1-p_i)\big]$$

**Q.** y = [1, 0, 1, 0], p = [0.9, 0.2, 0.6, 0.4]. Log loss?

| i | y | p | probability given to the true class | −ln(that) |
|---|---|---|---|---|
| 1 | 1 | 0.9 | 0.9 | 0.105 |
| 2 | 0 | 0.2 | 1 − 0.2 = 0.8 | 0.223 |
| 3 | 1 | 0.6 | 0.6 | 0.511 |
| 4 | 0 | 0.4 | 1 − 0.4 = 0.6 | 0.511 |

- Sum: $0.105 + 0.223 + 0.511 + 0.511 = 1.350$
- **Answer: $1.350 / 4 = 0.338$**

Reference point: always guessing $0.5$ gives $\ln 2 = 0.693$.

### **1.14 Brier score**

$$\text{Brier}=\frac1N\sum_i(p_i-y_i)^2$$

**Q.** Same data?

| i | p − y | squared |
|---|---|---|
| 1 | 0.9 − 1 = −0.1 | 0.01 |
| 2 | 0.2 − 0 = 0.2 | 0.04 |
| 3 | 0.6 − 1 = −0.4 | 0.16 |
| 4 | 0.4 − 0 = 0.4 | 0.16 |

- Sum: $0.37$
- **Answer: $0.37 / 4 = 0.0925$** (range $0$ to $1$, lower is better)

### **1.15 Expected calibration error (ECE)**

**Definition.** Does a "70% confident" model get 70% right? Split predictions into bins by confidence; compare average confidence with accuracy in each bin, weighted by bin size.

$$ECE=\sum_{b}\frac{|B_b|}{N}\,\big|\text{acc}(B_b)-\text{conf}(B_b)\big|$$

**Q.** Confidences 0.9, 0.8, 0.7, 0.6; correct = 1, 1, 0, 1. Two bins (≥ 0.75 and < 0.75)?

| Bin | Items | Avg confidence | Accuracy | Gap | Weight (size / 4) | Gap × weight |
|---|---|---|---|---|---|---|
| High | 0.9, 0.8 | 0.85 | 2/2 = 1.0 | 0.15 | 0.5 | 0.075 |
| Low | 0.7, 0.6 | 0.65 | 1/2 = 0.5 | 0.15 | 0.5 | 0.075 |

- **Answer: $ECE = 0.075 + 0.075 = 0.15$**

With one single bin, average confidence 0.75 equals accuracy 0.75 and ECE would be 0. That is why bins matter.

---

## **2. Multi-class and multi-label**

### **2.1 Macro, micro, weighted averages**

| Average | Definition |
|---|---|
| Macro | compute the metric per class, then take the plain mean |
| Micro | pool TP, FP, FN over all classes first, then compute (equals accuracy for single-label tasks) |
| Weighted | per-class mean weighted by each class's support (number of true examples) |

**Q.** Three classes. Given (TP, FP, FN) and support: A (50, 10, 10) support 60; B (30, 10, 20) support 50; C (5, 5, 15) support 20. Compute macro, micro, weighted F1.

**Step 1: per-class precision, recall, F1**

| Class | Precision = TP/(TP+FP) | Recall = TP/(TP+FN) | F1 |
|---|---|---|---|
| A | 50/60 = 0.833 | 50/60 = 0.833 | 0.833 |
| B | 30/40 = 0.750 | 30/50 = 0.600 | 2 × 0.75 × 0.6 / 1.35 = 0.667 |
| C | 5/10 = 0.500 | 5/20 = 0.250 | 2 × 0.5 × 0.25 / 0.75 = 0.333 |

**Step 2: macro F1** (plain mean)

- (0.833 + 0.667 + 0.333) / 3 = 1.833 / 3
- **Macro F1 = 0.611**

**Step 3: micro F1** (pool the counts)

- TP = 50 + 30 + 5 = 85; FP = 10 + 10 + 5 = 25; FN = 10 + 20 + 15 = 45
- P = 85 / (85 + 25) = 85 / 110 = 0.773
- R = 85 / (85 + 45) = 85 / 130 = 0.654
- F1 = 2 × 0.773 × 0.654 / (0.773 + 0.654) = 0.708
- **Micro F1 = 0.708**

**Step 4: weighted F1** (weight by support, total 130)

- 0.833 × 60 = 50.0
- 0.667 × 50 = 33.3
- 0.333 × 20 = 6.7
- Sum = 90.0, then 90.0 / 130
- **Weighted F1 = 0.692**

The weak small class C drags macro down most. Report macro when rare classes matter.

### **2.2 Top-k accuracy**

**Definition.** A prediction is correct if the true class is among the k highest-scored classes.

$$\text{Top-}k=\frac1N\sum_i\mathbf 1[y_i\in \text{top-}k(\hat p_i)]$$

**Q.** 4 images. The true class ranks 1st, 3rd, 2nd, 6th in the model's scores. Top-1 and top-3?

| Image | True class rank | In top-1? | In top-3? |
|---|---|---|---|
| 1 | 1 | yes | yes |
| 2 | 3 | no | yes |
| 3 | 2 | no | yes |
| 4 | 6 | no | no |

- **Top-1 = 1 / 4 = 0.25**
- **Top-3 = 3 / 4 = 0.75**

### **2.3 Multi-label**

Each label is a separate yes/no. Report micro or macro $F_1$ across labels, plus **Hamming loss** (fraction of wrong label slots) and **subset accuracy** (all labels of an example exactly right).

**Q.** True labels [1, 0, 1], predicted [1, 1, 1]. Hamming loss and subset accuracy for this example?

- Slot 1: 1 vs 1, right. Slot 2: 0 vs 1, wrong. Slot 3: 1 vs 1, right.
- Wrong slots: $1$ out of $3$
- **Hamming loss: $1 / 3 = 0.333$**
- Not an exact match, so **subset accuracy: $0$**

---

## **3. Regression**

With y_i true values, ŷ_i predictions, ȳ the mean of y.

| Metric | Formula | Notes |
|---|---|---|
| MAE | $\frac{1}{N}\sum |y - \hat y|$ | same units as $y$, robust to outliers |
| MSE | $\frac{1}{N}\sum (y - \hat y)^2$ | punishes large errors |
| RMSE | $\sqrt{\text{MSE}}$ | same units as $y$ |
| $R^2$ | $1 - \frac{\sum(y - \hat y)^2}{\sum(y - \bar y)^2}$ | share of variance explained; can be negative |

**Q.** y = [3, 5, 2, 7], ŷ = [2.5, 5, 4, 8]. Compute all four.

**Step 1: errors**

| i | y | ŷ | error y − ŷ | absolute | squared |
|---|---|---|---|---|---|
| 1 | 3 | 2.5 | 0.5 | 0.5 | 0.25 |
| 2 | 5 | 5 | 0 | 0 | 0 |
| 3 | 2 | 4 | −2 | 2 | 4 |
| 4 | 7 | 8 | −1 | 1 | 1 |
| Sum | | | | 3.5 | 5.25 |

**Step 2: the first three**

- **MAE:** $3.5 / 4 = 0.875$
- **MSE:** $5.25 / 4 = 1.3125$
- **RMSE:** $\sqrt{1.3125} = 1.146$

**Step 3: R²**

- Mean: $\bar y = (3 + 5 + 2 + 7) / 4 = 4.25$
- Squared deviations: $(3 - 4.25)^2 = 1.5625$; $(5 - 4.25)^2 = 0.5625$; $(2 - 4.25)^2 = 5.0625$; $(7 - 4.25)^2 = 7.5625$
- Total sum of squares: $SS_{tot} = 1.5625 + 0.5625 + 5.0625 + 7.5625 = 14.75$
- Residual sum of squares: $SS_{res} = 5.25$
- Substitute: $R^2 = 1 - 5.25 / 14.75 = 1 - 0.356$
- **Answer: $R^2 = 0.644$**

---

## **4. Token and span tasks**

### **4.1 Entity-level F1 (NER)**

**Definition.** A predicted entity is a TP only if both its type and its exact span match a true entity. Then precision, recall, and F1 as in section 1, counted over entities, not tokens.

**Q.** Truth: PER "Ada Lovelace", LOC "London", ORG "Royal Society". Prediction: PER "Ada Lovelace", LOC "London", ORG "Society" (span wrong), PER "Royal" (spurious). P, R, F1?

| Predicted entity | Matches a true entity exactly? |
|---|---|
| PER "Ada Lovelace" | yes (TP) |
| LOC "London" | yes (TP) |
| ORG "Society" | no (FP; the true span was "Royal Society") |
| PER "Royal" | no (FP) |

- Counts: $TP = 2$, $FP = 2$, $FN = 1$ (the ORG "Royal Society" was missed)
- Precision: $P = 2 / (2 + 2) = 0.5$
- Recall: $R = 2 / (2 + 1) = 0.667$
- F1 calculation: $2 \times 0.5 \times 0.667 / (0.5 + 0.667) = 0.667 / 1.167$
- **Answer: $F_1 = 0.571$**

Tool: `seqeval` (note 07).

### **4.2 Extractive QA: exact match and token F1**

$$EM=\mathbf 1[\text{norm(pred)}=\text{norm(truth)}],\qquad F_1=\frac{2PR}{P+R}\text{ over shared tokens}$$

Normalization: lowercase, remove punctuation and articles (a, an, the).

**Q.** Truth "the Eiffel Tower", prediction "Eiffel Tower in Paris".

- Normalized truth tokens: {eiffel, tower} ($2$ tokens)
- Normalized prediction tokens: {eiffel, tower, in, paris} ($4$ tokens)
- The strings differ, so **EM = 0**
- Shared tokens: $2$
- Precision: $P = 2 / 4 = 0.5$; recall: $R = 2 / 2 = 1.0$
- F1 calculation: $2 \times 0.5 \times 1.0 / 1.5$
- **Answer: $F_1 = 0.667$**

---

## **5. Language modelling**

### **5.1 Cross-entropy and perplexity**

$$H=-\frac1T\sum_{t=1}^{T}\ln p(x_t\mid x_{<t}),\qquad PPL=e^{H}$$

Perplexity is the effective number of equally likely choices per token. Lower is better. Compare models only if they share a tokenizer and the same text.

**Q1.** A model assigns probabilities 0.5, 0.25, 0.125 to three true tokens. Perplexity?

| Token | p | −ln p |
|---|---|---|
| 1 | 0.5 | 0.693 |
| 2 | 0.25 | 1.386 |
| 3 | 0.125 | 2.079 |

- Sum: $4.158$
- Cross-entropy: $H = 4.158 / 3 = 1.386$
- Perplexity: $PPL = e^{1.386}$
- **Answer: $PPL = 4.0$**

**Q2.** What perplexity does a uniform guess over a 50,000-token vocabulary get?

- Probability per token: $p = 1 / 50000$
- Negative log probability: $-\ln p = \ln 50000$
- Thus $H = \ln 50000$ and $PPL = e^{\ln 50000}$
- **Answer: $50{,}000$**

### **5.2 Entropy and KL divergence**

$$H(P)=-\sum_x P(x)\log P(x),\qquad D_{KL}(P\Vert Q)=\sum_x P(x)\log\frac{P(x)}{Q(x)}$$

KL is not symmetric. It appears in distillation and in RLHF-style penalties that keep a tuned model near its base.

**Q1.** Entropy in bits of P = [0.5, 0.25, 0.25]?

| x | P(x) | log₂ P(x) | −P log₂ P |
|---|---|---|---|
| 1 | 0.5 | −1 | 0.5 |
| 2 | 0.25 | −2 | 0.5 |
| 3 | 0.25 | −2 | 0.5 |

- **Answer: $0.5 + 0.5 + 0.5 = 1.5$ bits**

**Q2.** KL(P‖Q) for P = [0.5, 0.5], Q = [0.9, 0.1], natural log?

| x | P | Q | P × ln(P/Q) |
|---|---|---|---|
| 1 | 0.5 | 0.9 | 0.5 × ln(0.556) = 0.5 × (−0.588) = −0.294 |
| 2 | 0.5 | 0.1 | 0.5 × ln(5) = 0.5 × 1.609 = 0.805 |

- **Answer: $-0.294 + 0.805 = 0.511$ nats**

---

## **6. Text generation overlap metrics**

All of section 6 uses one reference and one candidate:

- Reference: **"the cat sat on the mat"** (6 tokens)
- Candidate: **"the cat on the mat"** (5 tokens)

### **6.1 ROUGE-N**

$$R_N=\frac{\#\text{ overlapping n-grams}}{\#\text{ n-grams in reference}},\quad P_N=\frac{\#\text{ overlapping n-grams}}{\#\text{ n-grams in candidate}}$$

Overlap counts are clipped: an n-gram counts at most as often as it appears in the reference.

**Q1.** ROUGE-1?

- Overlap counts: the ($2$, appears twice in both), cat ($1$), on ($1$), mat ($1$), for a total of $5$
- Precision: $P = 5 / 5 = 1.0$
- Recall: $R = 5 / 6 = 0.833$
- F1 calculation: $2 \times 1.0 \times 0.833 / 1.833$
- **Answer: $0.909$**

**Q2.** ROUGE-2?

| | Bigrams | Count |
|---|---|---|
| Reference | the-cat, cat-sat, sat-on, on-the, the-mat | 5 |
| Candidate | the-cat, cat-on, on-the, the-mat | 4 |
| Overlap | the-cat, on-the, the-mat | 3 |

- Precision: $P = 3 / 4 = 0.75$
- Recall: $R = 3 / 5 = 0.60$
- F1 calculation: $2 \times 0.75 \times 0.60 / 1.35 = 0.90 / 1.35$
- **Answer: $0.667$**

### **6.2 ROUGE-L**

Uses the longest common subsequence (LCS), so word order matters but gaps are allowed. P = LCS / candidate length, R = LCS / reference length.

**Q.** ROUGE-L?

- Longest common subsequence: "the cat on the mat" (skipping "sat" in the reference), length $5$
- Precision: $P = 5 / 5 = 1.0$
- Recall: $R = 5 / 6 = 0.833$
- **Answer: $F_1 = 0.909$**

### **6.3 BLEU**

$$BLEU=BP\cdot\exp\Big(\sum_{n=1}^{N}w_n\ln p_n\Big),\quad BP=\begin{cases}1&c>r\\ e^{1-r/c}&c\le r\end{cases}$$

p_n = clipped n-gram precision, w_n = 1/N, c = candidate length, r = reference length. BP is the brevity penalty that punishes short candidates.

**Q.** BLEU-2 (N = 2) for the pair above?

- Unigram precision: $p_1 = 5 / 5 = 1.0$
- Bigram precision: $p_2 = 3 / 4 = 0.75$
- Brevity penalty: $c = 5$, $r = 6$, and $c \le r$; therefore $BP = e^{(1 - 6/5)} = e^{-0.2} = 0.819$
- Geometric mean: $\exp(0.5 \times (\ln 1.0 + \ln 0.75)) = \exp(0.5 \times (0 - 0.288)) = \exp(-0.144) = 0.866$
- **Answer: $0.819 \times 0.866 = 0.709$**

Standard BLEU uses N = 4 and a corpus of many sentences. Use `sacrebleu` so tokenization is the same for everyone.

### **6.4 chrF, METEOR, BERTScore (definitions)**

| Metric | Idea |
|---|---|
| chrF | F-score on character n-grams; works for languages without clear word boundaries |
| METEOR | unigram match with stems and synonyms, plus a fragmentation penalty |
| BERTScore | match each token to the most similar token by embedding cosine similarity, then average precision and recall |

These are computed with libraries in lab 13, not by hand.

### **6.5 Cosine similarity**

$$\cos(a,b)=\frac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}$$

**Q.** a = [1, 2, 3], b = [2, 0, 1].

- Dot product: $1 \times 2 + 2 \times 0 + 3 \times 1 = 5$
- Norm of $a$: $\lVert a \rVert = \sqrt{1 + 4 + 9} = \sqrt{14} = 3.742$
- Norm of $b$: $\lVert b \rVert = \sqrt{4 + 0 + 1} = \sqrt{5} = 2.236$
- Denominator: $3.742 \times 2.236 = 8.367$
- **Answer: $5 / 8.367 = 0.598$**

---

## **7. Speech recognition**

**Word error rate** uses the edit distance (minimum substitutions S, deletions D, insertions I) between reference and hypothesis.

$$WER=\frac{S+D+I}{N_{ref}},\qquad CER=\text{same on characters}$$

**Q1.** Reference "the cat sat on the mat", hypothesis "the cat sit on mat". WER?

| Position | Reference | Hypothesis | Error |
|---|---|---|---|
| 1 | the | the | none |
| 2 | cat | cat | none |
| 3 | sat | sit | substitution (S = 1) |
| 4 | on | on | none |
| 5 | the | (missing) | deletion (D = 1) |
| 6 | mat | mat | none |

- Total edits: $S + D + I = 1 + 1 + 0 = 2$
- Reference length: $N_{ref} = 6$
- **Answer: $WER = 2 / 6 = 0.333$**

**Q2.** CER of hypothesis "sitting" against reference "kitten"?

- Edits: $k \to s$ (substitution), $e \to i$ (substitution), and insert $g$ at the end, for $3$ edits
- Reference length: $6$ characters
- **Answer: $CER = 3 / 6 = 0.50$**

WER can exceed $1$ if there are many insertions.

Complete function:

```python
def edit_distance(a, b):
    """Levenshtein distance between two sequences (lists of words or strings of characters)."""
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1,                      # deletion
                          d[i][j - 1] + 1,                      # insertion
                          d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))   # substitution
    return d[-1][-1]

def wer(reference, hypothesis):
    ref, hyp = reference.split(), hypothesis.split()
    return edit_distance(ref, hyp) / len(ref)
```

---

## **8. Code generation: pass@k**

**Definition.** Probability that at least one of k sampled solutions passes the tests. The unbiased estimate from n samples, c of which passed:

$$\text{pass@}k=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}$$

**Q.** n = 10 samples, c = 3 correct. pass@1, pass@2, pass@5?

Here $n - c = 7$ samples are wrong. The fraction is the chance that all $k$ drawn samples are wrong.

| $k$ | $\binom{7}{k}$ | $\binom{10}{k}$ | All-wrong chance | **pass@$k = 1 -$ that** |
|---|---|---|---|---|
| $1$ | $7$ | $10$ | $0.700$ | **$0.300$** |
| $2$ | $21$ | $45$ | $0.467$ | **$0.533$** |
| $5$ | $21$ | $252$ | $0.083$ | **$0.917$** |

```python
import math

def pass_at_k(n, c, k):
    """Unbiased pass@k estimate from n samples with c correct."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)
```

---

## **9. Retrieval and ranking**

### **9.1 Recall@k and precision@k**

$$\text{Recall@}k=\frac{\#\text{relevant in top }k}{\#\text{relevant overall}},\quad \text{Precision@}k=\frac{\#\text{relevant in top }k}{k}$$

**Q.** 4 relevant documents exist; the top 5 results contain 2 of them.

- Recall@$5$: $2 / 4 =$ **$0.50$**
- Precision@$5$: $2 / 5 =$ **$0.40$**

### **9.2 Mean reciprocal rank (MRR)**

$$MRR=\frac1Q\sum_{q=1}^{Q}\frac1{\text{rank}_q}$$

rank_q is the position of the first relevant result for query q.

**Q.** First relevant result at ranks 2, 1, 3 for three queries.

| Query | rank | 1 / rank |
|---|---|---|
| 1 | 2 | 0.500 |
| 2 | 1 | 1.000 |
| 3 | 3 | 0.333 |

- Sum: $1.833$
- **Answer: $MRR = 1.833 / 3 = 0.611$**

### **9.3 nDCG**

$$DCG@k=\sum_{i=1}^{k}\frac{2^{rel_i}-1}{\log_2(i+1)},\qquad nDCG@k=\frac{DCG@k}{IDCG@k}$$

IDCG is the DCG of the best possible ordering. It uses graded relevance.

**Q.** Retrieved relevance grades in order: [3, 2, 3, 0, 1]. nDCG@5?

**Step 1: DCG of the actual order**

| Position i | rel | gain 2^rel − 1 | log₂(i + 1) | gain / log |
|---|---|---|---|---|
| 1 | 3 | 7 | 1.000 | 7.000 |
| 2 | 2 | 3 | 1.585 | 1.893 |
| 3 | 3 | 7 | 2.000 | 3.500 |
| 4 | 0 | 0 | 2.322 | 0.000 |
| 5 | 1 | 1 | 2.585 | 0.387 |
| | | | **DCG** | **12.780** |

**Step 2: ideal order** [3, 3, 2, 1, 0]

| Position i | rel | gain | log₂(i + 1) | gain / log |
|---|---|---|---|---|
| 1 | 3 | 7 | 1.000 | 7.000 |
| 2 | 3 | 7 | 1.585 | 4.416 |
| 3 | 2 | 3 | 2.000 | 1.500 |
| 4 | 1 | 1 | 2.322 | 0.431 |
| 5 | 0 | 0 | 2.585 | 0.000 |
| | | | **IDCG** | **13.347** |

**Step 3: Normalize**

- $nDCG = 12.780 / 13.347$
- **Answer: $0.957$**

---

## **10. Chat and instruction models**

| Metric | Definition |
|---|---|
| Win rate | share of pairwise comparisons where model A is preferred over B (ties counted as half) |
| Elo or Bradley-Terry rating | a score per model fitted from many pairwise outcomes |
| Judge score | a judge model grades answers against a written rubric (watch for length and position bias) |
| Exact-answer accuracy | for math or multiple choice, accuracy of the extracted final answer |
| Refusal rate / format validity | share of answers refused, or that parse as valid JSON |

**Q1.** Model A beats B in 60 comparisons, loses 30, ties 10. Win rate with ties as half?

- Wins: $60$
- Ties count as $10 \times 0.5 = 5$
- Win-rate calculation: $(60 + 5) / 100$
- **Answer: $0.65$**

**Q2.** Is 0.65 on 100 comparisons clearly above 0.5?

- Standard error: $\sqrt{0.65 \times 0.35 / 100} = \sqrt{0.002275} = 0.048$
- Approximate $95\%$ interval: $0.65 \pm 1.96 \times 0.048 = 0.65 \pm 0.094$
- Interval: $0.556$ to $0.744$
- **Answer:** the interval excludes 0.5, so the lead is probably real, but it is a modest one. More comparisons would narrow it.

---

## **11. Confidence in any metric**

For a proportion metric like accuracy:

$$SE=\sqrt{\frac{p(1-p)}{N}},\qquad \text{95% interval}\approx p\pm 1.96\,SE$$

**Q.** Accuracy 0.80 on 500 test examples. Is a rival at 0.82 clearly better?

- Standard error: $SE = \sqrt{0.80 \times 0.20 / 500} = \sqrt{0.00032} = 0.0179$
- Margin: $1.96 \times 0.0179 = 0.035$
- Interval: $0.80 \pm 0.035 = 0.765$ to $0.835$
- **Answer:** 0.82 lies inside the interval, so the rival is **not** clearly better.

For other metrics (F1, BLEU, ROUGE), use bootstrap resampling: resample the test set with replacement 1,000 times, recompute the metric each time, and read the 2.5th and 97.5th percentiles.

---

## **12. One-page cheat sheet**

| Metric | Formula | Range | Better |
|---|---|---|---|
| Accuracy | $\frac{TP+TN}{N}$ | $0$ to $1$ | higher |
| Precision | $\frac{TP}{TP+FP}$ | $0$ to $1$ | higher |
| Recall | $\frac{TP}{TP+FN}$ | $0$ to $1$ | higher |
| Specificity | $\frac{TN}{TN+FP}$ | $0$ to $1$ | higher |
| $F_1$ | $\frac{2PR}{P+R}$ | $0$ to $1$ | higher |
| $F_\beta$ | $\frac{(1+\beta^2)PR}{\beta^2P+R}$ | $0$ to $1$ | higher |
| Balanced accuracy | $\frac{R + \text{specificity}}{2}$ | $0$ to $1$ | higher |
| MCC | see 1.9 | −1 to 1 | higher |
| Cohen's $\kappa$ | $\frac{p_o - p_e}{1 - p_e}$ | $-1$ to $1$ | higher |
| ROC-AUC | $P(\text{score}_+ > \text{score}_-)$ | $0$ to $1$ | higher |
| Average precision | mean precision at hits | 0 to 1 | higher |
| Log loss | $-\operatorname{mean}[y \ln p + (1-y)\ln(1-p)]$ | $0$ to $\infty$ | lower |
| Brier | $\operatorname{mean}(p-y)^2$ | $0$ to $1$ | lower |
| ECE | $\sum \text{weight} \times |\text{acc} - \text{conf}|$ | $0$ to $1$ | lower |
| MAE / MSE / RMSE | see section 3 | 0 to ∞ | lower |
| $R^2$ | $1 - SS_{res}/SS_{tot}$ | $-\infty$ to $1$ | higher |
| Perplexity | $\exp(\text{mean NLL})$ | $1$ to $\infty$ | lower |
| BLEU | $BP \times \exp(\sum w \ln p)$ | $0$ to $1$ | higher |
| ROUGE-N / L | overlap / LCS $F$-score | $0$ to $1$ | higher |
| WER / CER | $(S+D+I)/N$ | $0$ to $\infty$ | lower |
| pass@$k$ | $1 - \binom{n-c}{k}/\binom{n}{k}$ | $0$ to $1$ | higher |
| MRR | $\operatorname{mean}(1/\text{rank})$ | $0$ to $1$ | higher |
| nDCG | $DCG/IDCG$ | $0$ to $1$ | higher |

---

## **13. Practice questions**

Try them first. Then open the answers.

1. A spam filter flags 50 emails. 45 of them are spam. There are 90 spam emails in total. Compute precision, recall, and F1.
2. A model has TP = 8, FP = 2, FN = 12, TN = 978. Compute accuracy, recall, precision, F1, and MCC. Why is accuracy misleading?
3. A model has perplexity 20 on a test set. What is the average per-token NLL in nats?
4. Reference "i love machine learning", hypothesis "i love learning". Compute WER and ROUGE-1 recall.
5. For n = 20 samples with c = 4 correct, compute pass@3.

### **Answers**

**1. Spam filter**

- TP = 45; FP = 50 − 45 = 5; FN = 90 − 45 = 45
- Precision: $45 / 50 =$ **$0.90$**
- Recall: $45 / 90 =$ **$0.50$**
- F1: $2 \times 0.90 \times 0.50 / 1.40 =$ **$0.643$**

**2. Rare positives**

- Accuracy: $(8 + 978) / 1000 =$ **$0.986$**
- Recall: $8 / (8 + 12) =$ **$0.40$**
- Precision: $8 / (8 + 2) =$ **$0.80$**
- F1: $2 \times 0.80 \times 0.40 / 1.20 =$ **$0.533$**
- MCC numerator: $8 \times 978 - 2 \times 12 = 7824 - 24 = 7800$
- MCC denominator: $\sqrt{10 \times 20 \times 980 \times 990} = \sqrt{194{,}040{,}000} = 13{,}930$
- **MCC: $7800 / 13{,}930 = 0.560$**
- Accuracy is high only because almost all examples are negative. The model misses 60% of the positives.

**3. Perplexity to NLL**

- From $PPL = e^H$, $H = \ln 20$
- **Answer: $H = 2.996$ nats**

**4. WER and ROUGE-1 recall**

- Reference has 4 words: i, love, machine, learning. Hypothesis has 3: i, love, learning.
- One deletion ("machine"), S = 0, I = 0
- **WER: $1 / 4 = 0.25$**
- Overlapping unigrams = 3 (i, love, learning)
- **ROUGE-1 recall: $3 / 4 = 0.75$**

**5. pass@3**

- Wrong samples: $n - c = 16$
- Combinations: $\binom{16}{3} = 560$; $\binom{20}{3} = 1140$
- All-wrong probability: $560 / 1140 = 0.491$
- **Answer: pass@3 $= 1 - 0.491 = 0.509$**

---

## **Lab map**

| Lab | Covers |
|---|---|
| `13_evaluation_metrics` | implement each formula above in plain Python, compare with `evaluate` / scikit-learn, reproduce every worked answer, bootstrap an interval for F1 |

Result to save: `results/metrics_checked_by_hand.md` with a table of formula result against library result.