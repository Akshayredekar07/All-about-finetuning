# **02. LoRA math: one equation, and why every part of it is there**

## **Goal**

After this note you can write the LoRA forward pass from memory, say what every symbol is, and answer three questions without looking anything up: why does `B` start at zero, why is it computed as `B(Ax)` and never `BA` first, and how many parameters does it add. You will also know why the roadmap's example init (`randn * 0.01`) differs from what PEFT does.

## **Before you read**

You need matrix times vector, and the idea that a gradient says "which way to nudge each number." Nothing else. Note 01 section 6 (the SFT loss) helps but is not required: LoRA changes *which numbers get trained*, not the loss.

Plain words first, so the symbols are not scary:

- **Weight matrix `W`**: the big table of numbers inside one linear layer. It turns an input vector into an output vector.
- **Frozen**: we do not train it. No gradient, no update.
- **Rank**: how many independent directions a matrix can use. A matrix of rank 2 can be built from 2 "ingredient" rows and nothing more.
- **Adapter**: a small extra set of trainable numbers that sit next to a frozen model.

---

## **1. The problem LoRA solves**

Full fine-tuning trains every number in `W`. For a 4096 by 4096 matrix that is 16,777,216 numbers, in each of hundreds of matrices. For each trained number you must also keep a gradient and two Adam statistics. That is the memory bill (note 05 does the full arithmetic).

The LoRA idea: when you adapt a pretrained model, the *change* you make to `W` probably does not need all those numbers. The paper (Hu et al., 2021) bets that the change has low "intrinsic rank", meaning it can be described with a few directions. It builds on earlier work (Aghajanyan et al.) showing that pretrained models can still learn when you restrict them to a small random subspace. This is an empirical bet, not a theorem. It holds well for instruction tuning and less well for big domain shifts (section 9).

So instead of learning a new `W`, we freeze `W` and learn a small correction.

## **2. The equation**

Take one linear layer with frozen weight `W` of shape `(d, k)`: input has `k` numbers, output has `d` numbers. LoRA adds two small matrices:

- `A` with shape `(r, k)`: squeezes the input down to `r` numbers.
- `B` with shape `(d, r)`: expands those `r` numbers back to `d`.
- `r` is the rank, and `r` is much smaller than both `d` and `k`.

The forward pass is

$$h = Wx + \frac{\alpha}{r}\, B(Ax)$$

`x` is the input vector, `h` is the output, and `alpha` is a plain number you choose. The scale `s = alpha / r` multiplies the LoRA branch.

Read it left to right: the frozen layer does its normal job, and a small side path adds a correction. The "new weight" is

$$W' = W + \frac{\alpha}{r}\, BA$$

Both views give the same output. The difference is *how you compute it*, which is the whole point of section 5.

```mermaid
flowchart LR
    X["x (k numbers)"] --> W["W, frozen (d x k)"]
    X --> DR["dropout"]
    DR --> A["A (r x k), trainable"]
    A --> B["B (d x r), trainable"]
    B --> S["times s = alpha / r"]
    W --> P(("+"))
    S --> P
    P --> H["h (d numbers)"]
```

### **2.1 Symbols and shapes**

| Symbol | Meaning | Shape |
|---|---|---|
| `x` | input vector to the layer | `(k,)` |
| `W` | frozen pretrained weight | `(d, k)` |
| `A` | trainable down-projection | `(r, k)` |
| `B` | trainable up-projection | `(d, r)` |
| `r` | rank (the bottleneck size) | a number |
| `alpha` | scale knob you choose | a number |
| `s` | scale, `alpha / r` | a number |
| `h` | layer output | `(d,)` |
| `g` | gradient of the loss with respect to `h` | `(d,)` |

Shape rule, same as in a normal layer: rows are outputs, columns are inputs. Every product must line up: `A x` is `(r,k)` times `(k,)` which gives `(r,)`. Then `B (Ax)` is `(d,r)` times `(r,)` which gives `(d,)`. That matches the shape of `Wx`, so the two can be added.

**Key points**

- `W` stays frozen, only `A` and `B` train.
- The correction is `s * B(Ax)` and has the same shape as `Wx`.
- `s = alpha / r` is just a number that scales the correction.

Note the paper writes `h = Wx + BAx` with the `alpha / r` scale mentioned separately. Hu et al. treat `alpha` as roughly a learning rate knob. Libraries such as PEFT fold the scale into the layer, so what you will see in code is `scaling = lora_alpha / r`.

## **3. A worked example you can check by hand**

This is the roadmap's 3 by 3 example. Take `d = 3`, `k = 3`, `r = 2`, `alpha = 4`, so `s = 4 / 2 = 2`.

**Inputs**

$$x = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} \qquad A = \begin{bmatrix} 1 & 2 & 0 \\ 0 & 1 & 3 \end{bmatrix} \ (2 \times 3) \qquad B = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix} \ (3 \times 2) \qquad W = I$$

**Step 1. Compute $Ax$, row by row**

$$(Ax)_1 = 1 \cdot 1 + 2 \cdot 2 + 0 \cdot 3 = 1 + 4 + 0 = 5$$

$$(Ax)_2 = 0 \cdot 1 + 1 \cdot 2 + 3 \cdot 3 = 0 + 2 + 9 = 11$$

$$Ax = [5,\ 11]$$

**Step 2. Compute $B(Ax)$, row by row**

$$B(Ax)_1 = 1 \cdot 5 + 0 \cdot 11 = 5$$

$$B(Ax)_2 = 0 \cdot 5 + 1 \cdot 11 = 11$$

$$B(Ax)_3 = 1 \cdot 5 + 1 \cdot 11 = 16$$

$$B(Ax) = [5,\ 11,\ 16]$$

**Step 3. Scale by $s = 2$**

$$s \cdot B(Ax) = 2 \cdot [5, 11, 16] = [10,\ 22,\ 32]$$

**Step 4. Add the frozen path.** With $W = I$, $Wx = [1, 2, 3]$:

$$h = Wx + s\,B(Ax) = [1 + 10,\ 2 + 22,\ 3 + 32]$$

$$\boxed{h = [11,\ 24,\ 35]}$$

The LoRA branch adds $[10, 22, 32]$, which matches the roadmap.

**The other route: build $BA$ first**

Each row of $BA$ is a mix of the rows of $A$, weighted by the matching row of $B$:

$$(BA)_1 = 1 \cdot [1, 2, 0] + 0 \cdot [0, 1, 3] = [1,\ 2,\ 0]$$

$$(BA)_2 = 0 \cdot [1, 2, 0] + 1 \cdot [0, 1, 3] = [0,\ 1,\ 3]$$

$$(BA)_3 = 1 \cdot [1, 2, 0] + 1 \cdot [0, 1, 3] = [1,\ 3,\ 3]$$

Apply it to $x$, row by row:

$$(BAx)_1 = 1 \cdot 1 + 2 \cdot 2 + 0 \cdot 3 = 5$$

$$(BAx)_2 = 0 \cdot 1 + 1 \cdot 2 + 3 \cdot 3 = 11$$

$$(BAx)_3 = 1 \cdot 1 + 3 \cdot 2 + 3 \cdot 3 = 16$$

$$2 \cdot [5, 11, 16] = [10,\ 22,\ 32] \quad \text{(same as above)}$$

**Merge into the weights, $W' = W + 2\,BA$**

$$W'_1 = [1, 0, 0] + 2 \cdot [1, 2, 0] = [3,\ 4,\ 0]$$

$$W'_2 = [0, 1, 0] + 2 \cdot [0, 1, 3] = [0,\ 3,\ 6]$$

$$W'_3 = [0, 0, 1] + 2 \cdot [1, 3, 3] = [2,\ 6,\ 7]$$

$$(W'x)_1 = 3 \cdot 1 + 4 \cdot 2 + 0 \cdot 3 = 11$$

$$(W'x)_2 = 0 \cdot 1 + 3 \cdot 2 + 6 \cdot 3 = 24$$

$$(W'x)_3 = 2 \cdot 1 + 6 \cdot 2 + 7 \cdot 3 = 35$$

$$\boxed{W'x = [11,\ 24,\ 35]}$$

Same answer all three ways.

Status: these numbers were computed in the sandbox with a pure numeric script on 2026-12-17 (checked). The torch version is in Lab 01 and not run yet.

Notice `BA` has 3 rows but only 2 independent directions (row 3 is row 1 plus row 2). That is what "rank 2" means.

**Key points**

- `BA` is a `3 x 3` matrix but has only 2 independent rows (rank 2).
- Computing `B(Ax)` and `x(BA)^T` gives the same numbers.
- Merging `W + s*BA` gives the same output as the side path.

## **4. Why `B` starts at zero**

If `B = 0`, then `BA = 0`, so `h = Wx` exactly. Training starts from the unchanged base model. No random noise gets added to a model that took millions of dollars to pretrain. PEFT's docs describe this as making the adapter a no-op at the start, so it learns new behavior gradually.

The common worry: "if `B` is zero, does it get any gradient?" Yes. Let `g` be the gradient of the loss with respect to the output `h`. The chain rule gives

$$\frac{\partial L}{\partial B} = s\, g\,(Ax)^\top \qquad \frac{\partial L}{\partial A} = s\, B^\top g\, x^\top$$

Use the example above with a loss equal to the sum of the outputs, so `g = [1, 1, 1]`:

**Case 1: gradient of $B$ when $B = 0$**

$$\frac{\partial L}{\partial B}\ \text{row 1} = s \cdot g_1 \cdot (Ax) = 2 \cdot 1 \cdot [5, 11] = [10,\ 22]$$

$$\frac{\partial L}{\partial B}\ \text{row 2} = 2 \cdot 1 \cdot [5, 11] = [10,\ 22]$$

$$\frac{\partial L}{\partial B}\ \text{row 3} = 2 \cdot 1 \cdot [5, 11] = [10,\ 22]$$

$$\boxed{\frac{\partial L}{\partial B} \neq 0}$$

**Case 2: gradient of $A$ when $B = 0$**

$$(B^\top g)_1 = 0 \cdot 1 + 0 \cdot 1 + 0 \cdot 1 = 0$$

$$(B^\top g)_2 = 0 \cdot 1 + 0 \cdot 1 + 0 \cdot 1 = 0$$

$$\frac{\partial L}{\partial A} = s\,(B^\top g)\,x^\top = 2 \cdot [0, 0]^\top x^\top$$

$$\boxed{\frac{\partial L}{\partial A} = \text{all zeros}}$$

**Case 3: gradient of $A$ when $B$ is the matrix from section 3**

$$(B^\top g)_1 = 1 \cdot 1 + 0 \cdot 1 + 1 \cdot 1 = 2$$

$$(B^\top g)_2 = 0 \cdot 1 + 1 \cdot 1 + 1 \cdot 1 = 2$$

$$s \cdot B^\top g = 2 \cdot [2, 2] = [4,\ 4]$$

$$\frac{\partial L}{\partial A}\ \text{row 1} = 4 \cdot [1, 2, 3] = [4,\ 8,\ 12]$$

$$\frac{\partial L}{\partial A}\ \text{row 2} = 4 \cdot [1, 2, 3] = [4,\ 8,\ 12]$$

So at step 1, only `B` learns. Once `B` is nonzero, `A` gets a gradient from step 2 on. Two traps follow:

1. **Both zero never learns.** If `A = 0` and `B = 0`, both gradients are exactly zero forever. Exactly one of them must be zero.
2. **"B is zero so nothing happens on step 1" is wrong.** The *output change* is zero at step 1. The *gradient* is not.

Which one is zero is a convention. The reference code and PEFT zero `B`, and give `A` random values.

**Key points**

- `B = 0` means the model starts exactly at the base.
- Step 1: only `B` gets a gradient. Step 2 onward: `A` gets one too.
- `A = 0` and `B = 0` together never learn.

## **5. Why `B(Ax)`, never `BA` first**

Both orders are the same math, because matrix multiplication is associative. They are very different in cost. Use `d = k = 4096`, `r = 16`.

**Route 1: $B(Ax)$, per token**

$$\text{compute } Ax:\quad r \cdot k = 16 \cdot 4096 = 65{,}536$$

$$\text{compute } B(Ax):\quad d \cdot r = 4096 \cdot 16 = 65{,}536$$

$$\text{total} = 65{,}536 + 65{,}536 = \boxed{131{,}072 \text{ multiplications}}$$

The middle result is a vector of 16 numbers.

**Route 2: $(BA)x$**

$$\text{build } BA:\quad d \cdot r \cdot k = 4096 \cdot 16 \cdot 4096 = 268{,}435{,}456$$

$$\text{apply it, per token:}\quad d \cdot k = 4096 \cdot 4096 = 16{,}777{,}216$$

The middle result is a full $4096 \times 4096$ matrix, 16,777,216 numbers.

**Comparing**

$$\frac{16{,}777{,}216}{131{,}072} = \boxed{128} \quad \text{(applying } BA \text{ costs 128 times more per token)}$$

$$\frac{268{,}435{,}456}{131{,}072} = \boxed{2{,}048} \quad \text{(building } BA \text{ equals 2,048 tokens of Route 1)}$$

**Memory for a Llama-2-7B shaped model.** Weights in the linear layers of one block:

$$4 \cdot 16{,}777{,}216 + 3 \cdot 45{,}088{,}768 = 67{,}108{,}864 + 135{,}266{,}304 = 202{,}375{,}168$$

$$32 \cdot 202{,}375{,}168 = 6{,}476{,}005{,}376 \text{ numbers}$$

$$6{,}476{,}005{,}376 \cdot 2 \text{ bytes} = 12.95 \text{ GB in bf16}$$

$$6{,}476{,}005{,}376 \cdot 4 \text{ bytes} = 25.90 \text{ GB in fp32}$$

Two reasons it matters:

- **Compute.** Even if the full `BA` is built once and shared across the batch, applying it costs `d*k` per token, about 128 times more than the `B(Ax)` route (16,777,216 versus 131,072). Building it costs as much as 2,048 tokens of `B(Ax)` work, every step, for nothing.
- **Memory.** Autograd must keep `BA` (and a full-size gradient for it) alive for the backward pass. For a Llama-2-7B shaped model, the linear layers hold 6,476,005,376 numbers. Materializing `BA` for every adapted layer means a full-size copy of nearly every weight matrix: about 13 GB in bf16, 26 GB in fp32. That wipes out the reason to use LoRA.

The intermediate in `B(Ax)` has only `r` numbers per token. That is the "bottleneck," and it is why the memory stays small.

The only time you *do* build `BA` is at **merge** time (section 8), once, outside training.

**Key points**

- `B(Ax)` keeps an `r`-sized intermediate; `BA` first needs a full `d x k` matrix.
- Build `BA` only once, at merge time.

## **6. How many parameters it adds**

Per adapted matrix: `A` has `r*k` numbers and `B` has `d*r`, so

$$\text{params} = r\,(d + k)$$

| Matrix | r | LoRA params | Full params | Share |
|---|---|---|---|---|
| 4096 x 4096 | 8 | 65,536 | 16,777,216 | 0.39% |
| 4096 x 4096 | 16 | 131,072 | 16,777,216 | 0.78% |
| 4096 x 4096 | 64 | 524,288 | 16,777,216 | 3.13% |
| 4096 x 11008 | 16 | 241,664 | 45,088,768 | 0.54% |

Each row of the table, one line per step:

$$r = 8:\quad 8 \cdot (4096 + 4096) = 65{,}536 \qquad \frac{65{,}536}{16{,}777{,}216} = 0.0039 = 0.39\%$$

$$r = 64:\quad 64 \cdot (4096 + 4096) = 524{,}288 \qquad \frac{524{,}288}{16{,}777{,}216} = 0.0313 = 3.13\%$$

$$4096 \times 11008,\ r = 16:\quad 16 \cdot (4096 + 11008) = 241{,}664 \qquad \frac{241{,}664}{45{,}088{,}768} = 0.0054 = 0.54\%$$

One matrix, step by step (`d = k = 4096`, `r = 16`):

$$|A| = r \cdot k = 16 \cdot 4096 = 65{,}536$$

$$|B| = d \cdot r = 4096 \cdot 16 = 65{,}536$$

$$|A| + |B| = 131{,}072 \qquad \frac{131{,}072}{16{,}777{,}216} = 0.0078125 = 0.78\%$$

One Llama-2-7B shaped block (`d = 4096`, MLP width 11008, `r = 16`):

$$q, k, v, o:\quad 4 \cdot 16 \cdot (4096 + 4096) = 524{,}288$$

$$\text{gate}, \text{up}:\quad 2 \cdot 16 \cdot (4096 + 11008) = 483{,}328$$

$$\text{down}:\quad 16 \cdot (11008 + 4096) = 241{,}664$$

$$\text{one block} = 524{,}288 + 483{,}328 + 241{,}664 = 1{,}249{,}280$$

$$\text{32 blocks} = 32 \cdot 1{,}249{,}280 = \boxed{39{,}976{,}960}$$

$$\frac{39{,}976{,}960}{6{,}738{,}415{,}616} = 0.0059 = 0.59\%$$

$$q, v \text{ only:}\quad 32 \cdot 2 \cdot 16 \cdot (4096 + 4096) = 8{,}388{,}608$$

Whole model: a Llama-2-7B shaped network (32 layers, `d = 4096`, MLP width 11008, all seven linear layers per block adapted) at `r = 16` has 39,976,960 LoRA parameters, about 0.59% of 6.74B. Adapting only `q` and `v` gives 8,388,608.

Careful with models that use grouped-query attention (many recent ones): `k_proj` and `v_proj` are narrower, so the count differs. Count from the real config in Lab 02, do not reuse this number blindly.

Optimizer cost for those 39,976,960 numbers, if kept in fp32 with Adam:

$$\text{weight } 4 + \text{gradient } 4 + \text{two Adam states } 8 = 16 \text{ bytes each}$$

$$39{,}976{,}960 \cdot 16 = 639{,}631{,}360 \text{ bytes} \approx \boxed{640 \text{ MB}}$$

Small. The big memory cost is still the frozen base weights plus activations (note 05).

## **7. Initialization: the paper, PEFT, and the roadmap snippet**

Three versions exist, and they are not the same:

| Source | `A` init | `B` init |
|---|---|---|
| Paper (Hu et al.) | random Gaussian | zeros |
| PEFT default (`init_lora_weights=True`) | Kaiming uniform with `a = sqrt(5)` | zeros |
| PEFT `init_lora_weights="gaussian"` | normal with std `1/r` | zeros |
| Roadmap snippet | `randn * 0.01` | zeros |

I read PEFT's current source (`tuners/lora/layer.py`, main branch, 2026-12-17) and confirmed the Kaiming line and the zeros line. PEFT's docs say the default matches the reference implementation.

What does Kaiming uniform with `a = sqrt(5)` give? Its bound works out to `1 / sqrt(in_features)`. For `in_features = 4096`:

$$b = \frac{1}{\sqrt{4096}} = \frac{1}{64} = 0.015625$$

A uniform draw on $(-b, b)$ has standard deviation $b / \sqrt{3}$:

$$\frac{0.015625}{1.7321} = \boxed{0.0090}$$

The roadmap's `randn * 0.01` has standard deviation 0.01. Close in size, different in shape (uniform versus normal) and the PEFT value shrinks with width.

Why it matters: Lab 01 includes a parity test against PEFT. If you copy PEFT's `A` and `B` into your own layer, the init does not matter. If you instead compare *training behavior* from two different inits, you are comparing two experiments. So Lab 01 uses PEFT's init, and the difference is recorded here.

The init scale and `alpha` interact: scaling `A` up by a factor changes how fast `B` learns, much like a learning rate change. Thinking Machines (2025) analyze this and show the `1/r` prefactor makes the best learning rate roughly independent of `r`.

## **8. Merging, unmerging, and what it costs at inference**

Because the update is linear and additive, it folds into `W`:

$$W' = W + \frac{\alpha}{r}\, BA$$

Computing this once costs one `d*r*k` multiplication per matrix (the 268 million from section 5), paid once. After that, the layer is a normal linear layer of shape `(d, k)`: no extra matmuls, no extra latency. That is LoRA's headline advantage over classic adapter layers, which add sequential modules you cannot fold (the paper measured up to about 20 to 30% extra latency at batch size 1 for adapter variants on GPT-2 medium).

| Mode | Per-token work on this layer | Good for |
|---|---|---|
| Merged | `d*k` (same as base) | one task, simplest serving |
| Unmerged | `d*k + r*(d+k)`, about 0.78% more FLOPs at `r = 16` on 4096 square | many adapters on one base, easy swap and rollback |

The extra work, as a share of the base layer's work (`d = k = 4096`, `r = 16`):

$$\frac{r\,(d + k)}{d \cdot k} = \frac{131{,}072}{16{,}777{,}216} = 0.0078 = \boxed{0.78\%}$$

The FLOP gap is small. The real unmerged cost is extra small kernel launches, which hurts most at small batch. I am not putting a latency number here because I have not measured it. Lab 08 and Stage 10 measure it.

Things to watch:

- **Merge only in eval mode.** Dropout is active in training mode, so merged and unmerged outputs differ by dropout noise. In eval mode they agree up to rounding.
- **Rounding.** Merging in bf16 rounds the sum. Small deltas can lose precision. Unmerging by subtracting may not give back the exact original `W`. Expected, not yet measured: Lab 01 checks fp32, Lab 08 checks bf16.
- **Quantized base.** You cannot add a bf16 delta into 4-bit weights cleanly. The standard route is to reload the base in 16-bit and merge there. Details in note 06 and note 11.
- **Multiple adapters.** Several deltas can be summed onto one base, or kept separate and chosen per request. Serving side is Stage 10.

## **9. Where the low-rank bet breaks**

Read these before trusting "LoRA equals full fine-tuning":

- Thinking Machines (2025): on small to medium instruction and reasoning datasets, LoRA matched full fine-tuning in their log-loss experiments. When the dataset is big enough to exceed the adapter's capacity, LoRA falls behind. Their best LoRA learning rate was about 10 times the full fine-tuning rate.
- Biderman et al. (2024), "LoRA Learns Less and Forgets Less": at ranks 16 to 64, LoRA underperformed full fine-tuning on code and math, especially for continued pretraining. Rank 256 closed the gap on code instruction tuning. LoRA also forgot less of the base model's skills. They suggest `alpha = 2r` and a learning rate sweep in the 5e-5 to 5e-4 range.
- Both found that putting LoRA on the MLP layers matters more than on attention. Attention-only LoRA lagged even at a matched parameter count in Thinking Machines' test. This is why the default targets all linear layers (note 03).
- Thinking Machines also report LoRA is less tolerant of very large batch sizes. Raising the rank does not fix that.

Learning-rate correction: the roadmap's optimizer section says LoRA LR "10^-4 to 5x10^-5," which is a typo. The config table says 1e-4 to 5e-4, and that range is also consistent with the sources above. We use **1e-4 to 5e-4**.

## **10. The scale `alpha / r`, and rsLoRA**

With `alpha / r`, raising `r` and keeping `alpha` fixed makes the scale shrink. With `alpha = 2r`, the scale is always 2.

**Fixed $\alpha = 16$, scale $= \alpha / r$:**

$$r = 8:\quad 16 / 8 = 2.0$$

$$r = 16:\quad 16 / 16 = 1.0$$

$$r = 64:\quad 16 / 64 = 0.25$$

**$\alpha = 2r$, scale $= \alpha / r$:**

$$r = 8:\quad 16 / 8 = 2 \qquad r = 16:\quad 32 / 16 = 2 \qquad r = 64:\quad 128 / 64 = 2$$

**rsLoRA with $\alpha = 16$, scale $= \alpha / \sqrt{r}$:**

$$r = 8:\quad 16 / 2.828 = 5.66$$

$$r = 16:\quad 16 / 4 = 4.00$$

$$r = 64:\quad 16 / 8 = 2.00$$

Kalajdzievski (2023) argues the `1/r` scale slows learning at high rank and that `1/sqrt(r)` is the one that keeps adapters stable as `r` grows. PEFT exposes this as `use_rslora=True`, and its source divides by the square root of `r` in that case. Biderman et al. found `alpha = 2r` important at high ranks. Do not switch to rsLoRA on a hunch: note 04 sets the rule (reproduce a measured gap bigger than seed noise first), and Lab 05 tests it once at `r = 64`.

## **11. Why dropout sits on the LoRA branch input**

PEFT computes the output as the base result plus `lora_B(lora_A(dropout(x))) * scaling`. Dropout touches only the input of the LoRA branch.

- The frozen base path stays clean. Putting dropout on the shared input would add noise to a computation we are not training.
- Dropout is a regularizer for the new parameters, which are the only ones that can overfit.
- At eval dropout turns off, so merging stays exact.

Default in the roadmap: 0.05. Whether dropout helps on a small dataset is a thing to measure, not assume (note 03).

## **12. Hands-on: three training steps by hand**

This is the part to do with a pencil. We train one LoRA layer for three steps and watch the loss fall. It uses the same `A`, `x` and `s = 2` as section 3.

**Setup**

- `W` is the identity, so the base output is just `x = [1, 2, 3]`.
- `A = [[1, 2, 0], [0, 1, 3]]`, and `B` starts at zero (shape `3 x 2`).
- Target `y = [3, 4, 6]`.
- Loss: $L = \tfrac{1}{2}\sum_i (h_i - y_i)^2$.
- Learning rate `eta = 0.001`, plain gradient descent on both `A` and `B`.

**The three formulas**

Let `g` be the gradient of the loss with respect to the output:

$$g = \frac{\partial L}{\partial h} = h - y$$

Then, by the chain rule:

$$\frac{\partial L}{\partial B} = s \cdot g\,(Ax)^\top$$

$$\frac{\partial L}{\partial A} = s \cdot (B^\top g)\,x^\top$$

**Link to the MLP backprop notes.****Link to the MLP backprop notes.** LoRA is a tiny two-layer network with no activation in the middle. In bracket notation:

$$a^{[0]} = x \qquad z^{[1]} = A\,a^{[0]} \qquad a^{[1]} = z^{[1]} \ \text{(no activation)}$$

$$z^{[2]} = B\,a^{[1]} \qquad h = Wx + s\,z^{[2]}$$

```mermaid
flowchart LR
    a0["a[0] = x (3 numbers)"] --> z1["z[1] = A a[0] (2 numbers)"]
    z1 --> a1["a[1] = z[1]"]
    a1 --> z2["z[2] = B a[1] (3 numbers)"]
    z2 --> h["h = Wx + s z[2]"]
    h --> L["loss L"]
```

Backprop, same recipe as in the MLP notes:

$$\delta^{[2]} = \frac{\partial L}{\partial z^{[2]}} = s\,g$$

$$\frac{\partial L}{\partial B} = \delta^{[2]} (a^{[1]})^\top = s\,g\,(Ax)^\top$$

$$\delta^{[1]} = (B)^\top \delta^{[2]} \odot f'(z^{[1]}) = s\,B^\top g \quad (f' = 1,\ \text{no activation})$$

$$\frac{\partial L}{\partial A} = \delta^{[1]} (a^{[0]})^\top = s\,(B^\top g)\,x^\top$$

**Link to full fine-tuning.** Full fine-tuning would compute the gradient of the whole `W`: $G = g\,x^\top$, a `3 x 3` matrix. LoRA's gradients are slices of it:

$$\frac{\partial L}{\partial B} = s\,G\,A^\top \qquad \frac{\partial L}{\partial A} = s\,B^\top G$$

I checked both identities numerically at each step below. In words: LoRA only sees the full gradient through the two small windows `A` and `B`.

### **Step 1 (B is zero)**

Forward:

$$Ax = [5, 11]$$

$$B(Ax) = [0, 0, 0] \quad\text{(because } B = 0\text{)}$$

$$h = x + s \cdot 0 = [1, 2, 3]$$

$$g = h - y = [1-3,\ 2-4,\ 3-6] = [-2, -2, -3]$$

$$L = \tfrac{1}{2}(4 + 4 + 9) = \boxed{8.5}$$

Gradients:

$$\frac{\partial L}{\partial B}\ \text{row 1} = 2 \cdot (-2) \cdot [5, 11] = [-20, -44]$$

$$\frac{\partial L}{\partial B}\ \text{row 2} = 2 \cdot (-2) \cdot [5, 11] = [-20, -44]$$

$$\frac{\partial L}{\partial B}\ \text{row 3} = 2 \cdot (-3) \cdot [5, 11] = [-30, -66]$$

$$B^\top g = 0 \ \Rightarrow\ \frac{\partial L}{\partial A} = 0 \quad\text{(all zeros)}$$

Update (`A` does not change):

$$B_{\text{row 1}} = 0 - 0.001 \cdot [-20, -44] = [0.02, 0.044]$$

$$B_{\text{row 2}} = [0.02, 0.044]$$

$$B_{\text{row 3}} = 0 - 0.001 \cdot [-30, -66] = [0.03, 0.066]$$

### **Step 2 (B is small but not zero)**

Forward:

$$B(Ax)_1 = 0.02 \cdot 5 + 0.044 \cdot 11 = 0.1 + 0.484 = 0.584$$

$$B(Ax)_2 = 0.584$$

$$B(Ax)_3 = 0.03 \cdot 5 + 0.066 \cdot 11 = 0.15 + 0.726 = 0.876$$

$$s \cdot B(Ax) = [1.168,\ 1.168,\ 1.752]$$

$$h = [1, 2, 3] + [1.168, 1.168, 1.752] = [2.168,\ 3.168,\ 4.752]$$

$$g = h - y = [-0.832,\ -0.832,\ -1.248]$$

$$L = \tfrac{1}{2}(0.692224 + 0.692224 + 1.557504) = \boxed{1.470976}$$

Gradient of `B` (same recipe as step 1):

$$\frac{\partial L}{\partial B}\ \text{row 1} = 2 \cdot (-0.832) \cdot [5, 11] = [-8.32,\ -18.304]$$

$$\frac{\partial L}{\partial B}\ \text{row 3} = 2 \cdot (-1.248) \cdot [5, 11] = [-12.48,\ -27.456]$$

Gradient of `A`, now nonzero because `B` is nonzero:

$$(B^\top g)_1 = 0.02(-0.832) + 0.02(-0.832) + 0.03(-1.248) = -0.07072$$

$$(B^\top g)_2 = 0.044(-0.832) + 0.044(-0.832) + 0.066(-1.248) = -0.155584$$

$$s \cdot B^\top g = [-0.14144,\ -0.311168]$$

$$\frac{\partial L}{\partial A}\ \text{row 1} = -0.14144 \cdot [1, 2, 3] = [-0.14144,\ -0.28288,\ -0.42432]$$

$$\frac{\partial L}{\partial A}\ \text{row 2} = -0.311168 \cdot [1, 2, 3] = [-0.311168,\ -0.622336,\ -0.933504]$$

Update:

$$B_{\text{row 1}} = [0.02, 0.044] - 0.001 \cdot [-8.32, -18.304] = [0.02832,\ 0.062304]$$

$$A_{\text{row 1}} = [1, 2, 0] - 0.001 \cdot [-0.14144, -0.28288, -0.42432] = [1.000141,\ 2.000283,\ 0.000424]$$

$$A_{\text{row 2}} = [0, 1, 3] - 0.001 \cdot [-0.311168, -0.622336, -0.933504] = [0.000311,\ 1.000622,\ 3.000934]$$

### **Step 3 (A has started to move)**

Current weights, from the end of step 2:

$$A = \begin{bmatrix} 1.000141 & 2.000283 & 0.000424 \\ 0.000311 & 1.000622 & 3.000934 \end{bmatrix} \qquad B = \begin{bmatrix} 0.02832 & 0.062304 \\ 0.02832 & 0.062304 \\ 0.04248 & 0.093456 \end{bmatrix}$$

Forward:

$$(Ax)_1 = 1.000141 + 2 \cdot 2.000283 + 3 \cdot 0.000424 = 1.000141 + 4.000566 + 0.001272 \approx 5.00198$$

$$(Ax)_2 = 0.000311 + 2 \cdot 1.000622 + 3 \cdot 3.000934 = 0.000311 + 2.001244 + 9.002802 \approx 11.004356$$

$$B(Ax)_1 = 0.02832 \cdot 5.00198 + 0.062304 \cdot 11.004356 = 0.141656 + 0.685615 = 0.827271$$

$$B(Ax)_3 = 0.04248 \cdot 5.00198 + 0.093456 \cdot 11.004356 = 0.212484 + 1.028423 = 1.240907$$

$$s \cdot B(Ax) = [1.654543,\ 1.654543,\ 2.481814]$$

$$h = [1 + 1.654543,\ 2 + 1.654543,\ 3 + 2.481814] = [2.654543,\ 3.654543,\ 5.481814]$$

$$g = h - y = [-0.345457,\ -0.345457,\ -0.518186]$$

$$L = \tfrac{1}{2}(0.119340 + 0.119340 + 0.268517) = \boxed{0.253599}$$

Gradients:

$$\frac{\partial L}{\partial B}\ \text{row 1} = 2 \cdot (-0.345457) \cdot [5.00198, 11.004356] = [-3.455938,\ -7.603064]$$

$$\frac{\partial L}{\partial B}\ \text{row 3} = 2 \cdot (-0.518186) \cdot [5.00198, 11.004356] = [-5.183907,\ -11.404596]$$

$$(B^\top g)_1 = 0.02832(-0.345457) + 0.02832(-0.345457) + 0.04248(-0.518186) = -0.041579$$

$$(B^\top g)_2 = 0.062304(-0.345457) + 0.062304(-0.345457) + 0.093456(-0.518186) = -0.091474$$

$$s \cdot B^\top g = [-0.083158,\ -0.182949]$$

$$\frac{\partial L}{\partial A}\ \text{row 1} = -0.083158 \cdot [1, 2, 3] = [-0.083158,\ -0.166317,\ -0.249475]$$

$$\frac{\partial L}{\partial A}\ \text{row 2} = -0.182949 \cdot [1, 2, 3] = [-0.182949,\ -0.365897,\ -0.548846]$$

Update (learning rate 0.001):

$$B_{\text{row 1}} = [0.02832, 0.062304] - 0.001 \cdot [-3.455938, -7.603064] = [0.031776,\ 0.069907]$$

$$B_{\text{row 3}} = [0.04248, 0.093456] - 0.001 \cdot [-5.183907, -11.404596] = [0.047664,\ 0.104861]$$

$$A_{\text{row 1}} \approx [1.000225,\ 2.000449,\ 0.000674] \qquad A_{\text{row 2}} \approx [0.000494,\ 1.000988,\ 3.001482]$$

### **Result after three updates**

Forward once more with the new weights:

$$Ax \approx [5.003144,\ 11.006918]$$

$$s \cdot B(Ax) = [1.856882,\ 1.856882,\ 2.785323]$$

$$h = [2.856882,\ 3.856882,\ 5.785323]$$

$$g = [-0.143118,\ -0.143118,\ -0.214677]$$

$$L = \tfrac{1}{2}(0.020483 + 0.020483 + 0.046086) = \boxed{0.043526}$$

| Point in time | `h` | Loss |
|---|---|---|
| Start (`B = 0`) | `[1, 2, 3]` | 8.5 |
| Before step 2 update | `[2.168, 3.168, 4.752]` | 1.470976 |
| Before step 3 update | `[2.654543, 3.654543, 5.481814]` | 0.253599 |
| After step 3 update | `[2.856882, 3.856882, 5.785323]` | 0.043526 |

Three things to notice:

**1. `A` barely moves.** `B` changed by about 0.02 to 0.07 in step 1, while no entry of `A` changed by more than 0.001 in step 2. `A`'s gradient is multiplied by `B`, which starts tiny, so early in training `B` does most of the work.

**2. The loss shrinks by the same factor each step.** Updating $B$ alone moves the output by this fraction of the error:

$$\eta\, s^2\, \lVert Ax \rVert^2 = 0.001 \cdot 4 \cdot (5^2 + 11^2)$$

$$= 0.001 \cdot 4 \cdot (25 + 121)$$

$$= 0.001 \cdot 4 \cdot 146$$

$$= \boxed{0.584}$$

So each step closes 58.4% of the gap. The error shrinks by a factor of:

$$1 - 0.584 = 0.416$$

The loss is the error squared, so it shrinks by:

$$0.416^2 = 0.173$$

Check against step 2:

$$8.5 \cdot 0.173 = 1.47$$

This matches the step 2 loss of 1.470976 ✓

**3. The learning rate has a speed limit.** The error is multiplied by $(1 - \text{fraction})$ each step. It shrinks only if that factor has size below 1, which means the fraction must be below 2. With $\eta = 0.01$:

$$0.01 \cdot 4 \cdot 146 = 5.84$$

$$1 - 5.84 = -4.84$$

The error would flip sign and grow 4.84 times each step, so the loss rises. This is why a larger `alpha` (bigger $s$) behaves like a larger learning rate, and why `alpha` and the learning rate cannot be tuned independently.

**Merge check.** After step 3 the weights are:

$$BA = \begin{bmatrix} 0.03182 & 0.13354 & 0.20985 \\ 0.03182 & 0.13354 & 0.20985 \\ 0.04773 & 0.20031 & 0.31477 \end{bmatrix}$$

$$W' = I + 2 \cdot BA = \begin{bmatrix} 1.06364 & 0.26708 & 0.41969 \\ 0.06364 & 1.26708 & 0.41969 \\ 0.09545 & 0.40063 & 1.62954 \end{bmatrix}$$

$$(W'x)_1 = 1.06364 \cdot 1 + 0.26708 \cdot 2 + 0.41969 \cdot 3 = 1.06364 + 0.53416 + 1.25907 = 2.85687$$

$$(W'x)_2 = 0.06364 \cdot 1 + 1.26708 \cdot 2 + 0.41969 \cdot 3 = 0.06364 + 2.53416 + 1.25907 = 3.85687$$

$$(W'x)_3 = 0.09545 \cdot 1 + 0.40063 \cdot 2 + 1.62954 \cdot 3 = 0.09545 + 0.80126 + 4.88862 = 5.78533$$

$$\boxed{W'x \approx [2.85687,\ 3.85687,\ 5.78533]}$$

That equals the three-step output `h`, so the merged layer gives the same answer as the side path.

Status: all numbers in this section were computed in the sandbox with a plain numeric script on 2026-12-17 (checked). Lab 01 repeats it in torch (not run yet).

**Key points**

- Step 1: only `B` changes, because `A`'s gradient is multiplied by `B = 0`.
- From step 2, both change, but `A` moves much less than `B` at first.
- LoRA's gradients are `s*G*A^T` and `s*B^T*G`, where `G` is the full-weight gradient.
- The output moves by `eta * s^2 * ||Ax||^2` of the error per step, which must stay under 2 for stability.
- After merging, `W'x` equals the unmerged output.

## **13. Quick reference: all formulas**

| Step | Formula |
|---|---|
| LoRA forward | $h = Wx + s\,B(Ax)$ |
| Scale | $s = \alpha / r$ (rsLoRA: $\alpha / \sqrt{r}$) |
| Shapes | $W: (d,k)$, $A: (r,k)$, $B: (d,r)$ |
| Trainable params per matrix | $r(d + k)$ |
| Output gradient | $g = \partial L / \partial h$ |
| Gradient of `B` | $s\, g\,(Ax)^\top = s\,G A^\top$ |
| Gradient of `A` | $s\,(B^\top g)\,x^\top = s\,B^\top G$, with $G = g x^\top$ |
| Update | $A \leftarrow A - \eta \nabla_A L$, $B \leftarrow B - \eta \nabla_B L$ |
| Merge | $W' = W + s\,BA$ |
| Unmerge | $W = W' - s\,BA$ |
| Cost of `B(Ax)` per token | $r\,k + d\,r$ |
| Cost of forming `BA` | $d\,r\,k$ per forward call |

## **14. Code**

Status: **not run yet, run it in Lab 01.** The numbers in sections 3 and 12 were checked separately.

```python
# ── 1. Imports ──
    # torch only, no numpy
import math
import torch
from torch import nn


# ── 2. LoRA layer, forward only ──
    # A is random, B is zero, so the layer starts equal to the base layer
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)

        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # B(Ax), never BA
        lora = self.dropout(x) @ self.A.T @ self.B.T
        return self.base(x) + lora * self.scaling


# ── 3. Zero init means identical output ──
    # the max difference should print as 0.0
base = nn.Linear(8, 6)
layer = LoRALinear(base, r=2, alpha=4, dropout=0.0)
x = torch.randn(3, 8)

print("max abs diff:", (layer(x) - base(x)).abs().max().item())
```

## **15. What goes wrong (and what it looks like)**

| Symptom | Likely cause | Check |
|---|---|---|
| Loss does not move at all | Both `A` and `B` zero, or LoRA layers never attached (wrong module names) | Print trainable parameter count; it should not be 0 |
| Model output differs from base at step 0 | `B` not zero, or `init_lora_weights=False` left on | Compare logits before any training; expect equality |
| Trainable count is far from `sum r(d+k)` | Wrong target modules, or `lm_head` or embeddings included | Count by name |
| Merged model gives different text than the adapter | Merged in train mode, merged in low precision, or merged into a 4-bit base | Merge in eval mode on a 16-bit base, compare logits |
| High-rank run learns slower than low-rank | `alpha` fixed while `r` grows, so scale shrinks | Print `alpha / r`; try `alpha = 2r` first |
| Out of memory right after enabling LoRA | `BA` built in the forward pass instead of `B(Ax)` | Look for a `d x k` intermediate in your code |
| LoRA plateaus below full fine-tuning | Rank too low for the task or data larger than capacity | Compare against a higher rank before blaming the data |

## **16. What we do in the labs**

- Lab 01 (`01_lora_from_scratch.ipynb`): reproduce the 3 by 3 example in torch and confirm `[10, 22, 32]`. Build `LoRALinear` with PEFT's init, inject into all `nn.Linear` layers except `lm_head`, and test: zero-init equals base, gradients only on `A` and `B`, `B(Ax)` equals `x(BA)^T`, merged equals unmerged, trainable count equals `sum r(d+k)`. Copy the weights into a PEFT model and compare logits. Overfit 50 to 100 examples and plot the loss.
- Lab 01 also reproduces section 12: three training steps on the 3 by 3 layer, with the loss values `8.5`, `1.470976`, `0.253599` and the merged `W'x` check. Expect small float differences in the last digits.
- Lab 02: count LoRA parameters from a real model config instead of the Llama-2 shape used here.
- Lab 08: measure merge precision in bf16 and the unmerged versus merged outputs.

## **17. Check yourself**

1. Write the LoRA forward equation and give the shape of `A` and `B`.
   *`h = Wx + (alpha/r) B(Ax)`; `A` is `(r, k)`, `B` is `(d, r)`.*
2. Why does the model start identical to the base?
   *`B = 0` makes `BA = 0`, so the added term is exactly zero.*
3. In the 3 by 3 example, what are `Ax` and the scaled LoRA output?
   *`Ax = [5, 11]`; output `[10, 22, 32]` with `s = 2`.*
4. Who gets a gradient on step 1, and who on step 2?
   *`B` on step 1 (its gradient uses `Ax`, nonzero). `A` only once `B` is nonzero, so from step 2.*
5. How many trainable parameters for a 4096 by 4096 matrix at `r = 16`?
   *`16 * (4096 + 4096) = 131,072`, about 0.78% of 16,777,216.*
6. Why is `B(Ax)` used instead of `(BA)x`?
   *It keeps the intermediate at `r` numbers per token; `BA` would need a full `d x k` matrix per layer, with memory and compute close to what LoRA was meant to avoid.*

## **18. Interview questions on this topic (top 10)**

**How this list was built.** No trusted ranking of interview questions exists, so this is **not** a survey. I read several prep sources (list at the end) and kept the questions that repeat across them. The answers are written in my own words, not copied from any source. The two questions about `B(Ax)` and about counting parameters repeat less often in lists but I kept them because the roadmap's pre-flight asks for them, so treat their rank as a judgment call. Tip: interviewers test judgment, so always say *when* to use something, not only what it is.

Ordered by how often they showed up, most frequent first.

### **Q1. Explain LoRA in one minute.**

"LoRA freezes the pretrained weights and learns a small correction next to each layer. The correction is two thin matrices multiplied together, `B` and `A`, with a small rank `r`. The layer output is the normal output plus `alpha over r` times `B` applied to `A` applied to the input. Because only `A` and `B` train, you skip gradients and optimizer states for the big matrices, and the adapter file is tiny. After training you can fold the correction into the weights, so serving costs nothing extra. I would use it for style, format, and behavior changes on a fixed GPU budget."

**If they push:** *Does it save compute as well as memory?* Mostly memory. The backward pass still flows through the frozen layers, so compute savings are modest.

### **Q2. Why initialize `B` to zero?**

"So the adapter starts as a no-op and training begins from exactly the base model. `B` times `A` is zero at step 0 whatever `A` is. `A` is random so gradients are not dead. `B` gets a gradient right away, and once `B` moves, `A` starts getting gradient too. If both were zero, nothing would ever train. If both were random, I would corrupt the pretrained model before the first update."

**If they push:** *Does `B = 0` mean no learning on step one?* No. The output change is zero, but `B`'s gradient depends on `Ax`, which is not zero.

### **Q3. What do rank and alpha do?**

"Rank is the capacity of the update: the correction can use at most `r` independent directions. Alpha scales the correction by `alpha over r`. Keeping `alpha` proportional to `r`, commonly `alpha = 2r`, keeps the strength steady when I change rank, so I do not have to retune the learning rate. My starting point is `r = 16`, `alpha = 32`, and I only raise rank if a held-out metric plateaus and more or better data does not help."

**If they push:** *Is a higher rank always better?* No. It can overfit small data and with a fixed `alpha` the scale shrinks. For high rank some people use rsLoRA, which divides by the square root of `r`, but only after measuring a gap.

### **Q4. Why does low rank work at all?**

"The bet is that the change needed to adapt a pretrained model lives in a small subspace, because pretraining already built the features and tuning mostly reweights them. It is an empirical observation, not a guarantee. It holds well for instruction tuning and breaks down when the task is far from pretraining, like heavy code or math domain shift or continued pretraining. Then low ranks underperform full fine-tuning and I either raise the rank a lot or consider full fine-tuning."

**If they push:** *What evidence is there that it breaks?* Biderman et al. found ranks 16 to 64 lagged full fine-tuning on code, and rank 256 closed it for instruction tuning.

### **Q5. Why compute `B(Ax)` and not `BA` first?**

"Same math, very different cost. `Ax` gives a vector of `r` numbers, then `B` expands it. That is `r` times `k` plus `d` times `r` multiplications per token, about 131 thousand for a 4096 matrix at rank 16. Building the full `BA` makes a 4096 by 4096 matrix that autograd has to keep and give a gradient to. Across a 7B model that is about the size of the whole model again, which defeats the memory saving. I only build `BA` once at merge time."

**If they push:** *When is `BA` the right thing?* At merge time for serving, once, outside training.

### **Q6. Which layers should I target?**

"All the linear layers: `q`, `k`, `v`, `o` and the MLP's `gate`, `up`, `down`. The original paper used attention only, `q` and `v`, but later results, including QLoRA and the Thinking Machines study, show the MLP layers matter most, and attention-only lagged even at the same parameter count. I leave the embeddings and the output head frozen unless I add new tokens. Use attention-only only if I need the smallest possible adapter and have measured it is enough."

**If they push:** *How do I pick the names?* They vary by model. A wrong name means LoRA silently attaches to nothing, so I print the trainable parameter count.

### **Q7. How does merging work, and what is the inference overhead?**

"The correction is linear, so `W prime` equals `W` plus `alpha over r` times `B A`. I compute that once and store a normal checkpoint, so there is no extra latency and no PEFT dependency. Unmerged, I pay a couple of small extra matmuls per layer. The FLOPs are under one percent for rank 16, but extra kernel launches matter at small batch. I merge for a single-task deployment and keep adapters separate when I need to swap or serve several."

**If they push:** *Any merge pitfalls?* Merge in eval mode, merge on a 16-bit base not a 4-bit one, and re-evaluate afterward, since rounding can change outputs a little.

### **Q8. How many trainable parameters does LoRA add?**

"Per matrix it is `r` times `d plus k`. For a 4096 square matrix at rank 16 that is 131,072, about 0.8 percent of that matrix. On a 7B-shaped model with all linear layers at rank 16 it is about 40 million, roughly 0.6 percent. Attention-only on `q` and `v` is about 8 million. I always count from the real config because grouped-query attention changes the key and value widths."

**If they push:** *Where does the memory go then?* Mostly the frozen weights and the activations, not the adapter. Adapter plus Adam states is a few hundred MB.

### **Q9. LoRA versus full fine-tuning: when would you pick each?**

"LoRA when the data is small to medium, the task is a behavior, format or style change, and memory is tight. It is cheaper, easier to store and swap, and tends to forget less. Full fine-tuning when the dataset is large, the domain shift is big, like continued pretraining, or a measured gap shows LoRA at a sensible rank cannot close it. I would not decide from reading; I would run LoRA first, then check the gap on held-out data."

**If they push:** *Is the learning rate the same?* No. LoRA typically wants a learning rate around ten times higher.

### **Q10. LoRA versus QLoRA, and can you hold several adapters on one base?**

"QLoRA is LoRA on top of a base model stored in 4-bit NF4, so the frozen weights take far less memory while the adapter still trains in 16-bit. Same adapter math, different storage for the frozen part. Details are in note 06. For several adapters, since each is a small delta, I can keep one base in memory and attach a different adapter per request, or merge one for a dedicated replica. Serving engines such as vLLM support multiple LoRAs on one base."

**If they push:** *Can I merge a QLoRA adapter into the 4-bit weights?* Not cleanly. Reload the base in 16-bit, merge there, and re-quantize if needed. Note 11 covers it.

## **Sources**

Papers:

- Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021): https://arxiv.org/abs/2106.09685
- Kalajdzievski, "A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA" (2023): https://arxiv.org/abs/2312.03732
- Biderman et al., "LoRA Learns Less and Forgets Less" (2024): https://arxiv.org/abs/2405.09673
- Thinking Machines Lab, "LoRA Without Regret" (2025): https://thinkingmachines.ai/blog/lora/

Docs and code:

- PEFT LoRA reference: https://huggingface.co/docs/peft/en/package_reference/lora
- PEFT source, `tuners/lora/layer.py`: https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py

Interview prep sources read for section 18 (repeat questions only, answers are my own):

- AI Engineer Interview Questions, fine-tuning and alignment: https://github.com/ombharatiya/AI-Engineer-Interview-Questions/blob/main/05-fine-tuning-and-alignment/questions.md
- TechPrep, 94 fine-tuning interview questions: https://www.techprep.app/blog/fine-tuning-interview-questions
- Cloudsoftsol, 55 fine-tuning LLM interview questions: https://cloudsoftsol.com/blog/fine-tuning-llm-interview-questions/
- LoRA / PEFT interview cheat sheet (ARIS): https://wanshuiyin.github.io/ARIS-in-AI-Offer/tutorials/lora_peft_tutorial_en.html
- Fine-tuning and LoRA prep book: https://jobprep.soureetech.com/17-genai-ml/05-fine-tuning-peft/
- Interview Grill, adapters and LoRA: https://fahimfaisal.info/ml_and_llm_learning/25_adapters_lora/INTERVIEW_GRILL.html
- Paper-to-code mock interview on LoRA: https://primer.edge.bond/papers/lora-mock-interview/