# **Memory Formulas**


Will a model fit on my GPU, for running it or for fine-tuning it with LoRA or QLoRA? This note gives a quick estimate in three steps:

1. **Weights.** Total parameters (in billions) times bytes per parameter gives GB.
2. **Training extras.** Add adapter memory (16 bytes per trainable parameter) and about 4 GB for activations and buffers.
3. **Fit check.** The total must be at most your VRAM minus 1 GB.

Here 1 GB means 1 billion bytes, and sizes quoted in GiB are converted first (1 GiB = 1.0737 GB). Every estimate is checked against sizes published by the model makers, and a published number wins over an estimate. Model names, sizes and published figures come from the source files in section 7 and were not independently re-verified.


## **1. Weights Memory**


### **1.1 The formula**


$$
\text{weights (GB)} = N \times b
$$


**N** is the total parameters in billions, counting every expert in a mixture of experts model. **b** is the bytes per parameter. With N in billions, the answer comes out in GB directly.


| Precision | Bytes per parameter (b) |
|---|---|
| bf16 | 2.0 |
| int8 | 1.0 |
| 4 bit (ideal, lower bound) | 0.5 |
| 4 bit (real files, see section 2) | 0.55 to 0.75 |


### **1.2 Active parameters do not change memory**


A mixture of experts model picks a few experts for each token, so only some parameters do work. That lowers compute, not memory, because every expert must still sit in memory ready to be picked.


| Model | Total (N) | Active per token | Memory follows |
|---|---|---|---|
| Inkling 2 Mini | 26.4B | about 3.4B (5.4B counting loop passes) | 26.4B |
| Muse Glimmer | about 29.6B, dense | about 29.6B | 29.6B |


### **1.3 Worked example: Inkling 2 Mini**


| Step | Calculation | Result |
|---|---|---|
| 1. Take total parameters | N = 26.4 | 26.4B |
| 2. bf16 weights | 26.4 × 2.0 | 52.8 GB |
| 3. 4 bit weights, ideal | 26.4 × 0.5 | 13.2 GB |
| 4. 4 bit weights, real | 26.4 × 0.76 | about 20 GB |
| 5. Published sizes | Unsloth merged 16 bit file, official NVFP4 checkpoint | about 53 GB and about 20 GB |


$$
\boxed{52.8\text{ GB at bf16 and about 20 GB at real 4 bit (13.2 GB is only the ideal floor)}}
$$


The bf16 number matches the published one. The ideal 4 bit number is too low, and the next section explains why.


## **2. Why 4 Bit Is Not Exactly 0.5 Bytes**


Some parts stay in 16 bit, such as embeddings and the small gate layers that choose experts. The quantizer also stores scale values next to each block of weights. Both add a little, so the real bytes per parameter is above 0.5.


$$
b_{\text{real}} = \frac{\text{published size (GB)}}{N}
$$


| Model | Published 4 bit | N | Real b |
|---|---|---|---|
| Inkling 2 Mini, official NVFP4 and MXFP8 checkpoint | about 20 GB | 26.4B | 0.76 |
| Muse Glimmer, Unsloth dynamic 4 bit | 21 GB | 29.6B | 0.71 |
| Gemma 4 31B, Google Q4_0 | 17.5 GB | 30.7B | 0.57 |


$$
\boxed{\text{Use 0.55 to 0.75 bytes per parameter for 4 bit, and read the real file size}}
$$


The 29.6B Glimmer count is on its model card and includes a 1.8B vision encoder. Real bf16 files are also not exactly N times 2: Glimmer ships as about 56 GB and Gemma 4 31B is listed at 69.9 GB.


## **3. Training Memory**


Training needs more than the weights. A LoRA run keeps the base weights frozen and trains small adapters, so the extra memory comes from three places.


```mermaid
flowchart LR
    A[Weights N x b] --> D[Total training memory]
    B[Adapters, gradients, Adam states] --> D
    C[Activations and buffers] --> D
    D --> E{Fits in VRAM minus 1 GB?}
    E -->|Yes| F[Start the run]
    E -->|No| G[Smaller model, lower precision, shorter sequences]
```


### **3.1 Adapter memory**


Each trainable parameter needs 4 bytes for the weight, 4 for the gradient and 8 for the two Adam states, which is 16 bytes.


$$
\text{adapters (GB)} = \frac{M \times 16}{1000}
$$


M is the number of adapter parameters in millions. With 200M adapter parameters this gives 3.2 GB.


### **3.2 Activations and buffers**


This part grows with batch size and sequence length. It is the hardest piece to predict, so use about 4 GB as a starting guess and keep batch size 1 on tight cards.


### **3.3 Worked example: QLoRA on Inkling 2 Mini**


Use the real 4 bit bytes per parameter (0.76) from section 2, not the ideal 0.5.


| Step | Calculation | Result |
|---|---|---|
| 1. Weights at real 4 bit | 26.4 × 0.76 | about 20.1 GB |
| 2. Adapters | 200 × 16 / 1000 | 3.2 GB |
| 3. Activations and buffers | starting guess | 4.0 GB |
| 4. Total | 20.1 + 3.2 + 4.0 | about 27.3 GB |
| 5. Published numbers | Unsloth guide | 22 GB needed, 25.7 GiB (about 27.6 GB) benchmark peak |


$$
\boxed{\text{About 27.3 GB estimated, 27.6 GB published peak}}
$$


With the real 4 bit size, the estimate matches the published peak closely. The earlier ideal-0.5 estimate (20.4 GB) was too low for the same reason as in section 2. The 22 GB figure is the guide's stated requirement, so treat the peak as the safer number to plan around.


## **4. Does It Fit**


Keep about 1 GB free for the CUDA context and the display.


$$
\text{fits if } \text{need} \le \text{VRAM} - 1
$$


| Tier | VRAM | Typical use |
|---|---|---|
| A | 8 to 12 GB | Small models, fast loops |
| B | 22 to 24 GB | QLoRA on mid size models, only if need is below about 21 to 23 GB |
| C | 40 to 80 GB | Larger LoRA runs, and QLoRA on models like Inkling 2 Mini |
| D | multi-GPU rack | Serving large models only |


For Inkling 2 Mini, about 27.3 GB needs at least 28.3 GB of VRAM, so a 24 GB card is too tight and tier C is the safe choice. Two T4 cards (16 GB each, 32 GB total) worked in the published tests and one T4 did not, because the model has to be split across cards.


## **5. Traps**


| Trap | What to do |
|---|---|
| Using active parameters for memory | Use total parameters |
| Using 0.5 bytes for 4 bit | Use 0.55 to 0.75 or the real file size |
| Trusting a training guess over a published peak | Use the published number when it exists |
| Forgetting the 1 GB reserve | Subtract it before comparing |
| Mixing GB and GiB | 1 GB is 1 billion bytes; convert GiB by multiplying by 1.0737 |


## **6. Pre-flight Answers**


| Question | Answer |
|---|---|
| Which N goes in the formula? | Total parameters, all experts included |
| Does MoE save memory? | No, it saves compute only |
| What is the 4 bit rule of thumb? | About 0.55 to 0.75 bytes per parameter |
| How much extra for QLoRA? | Adapters plus about 4 GB, then check a published peak |


## **7. Code and Sources**


The script for this note is `vram_planning/estimate_vram.py`. Set `MY_GPU_GB` at the top of the file to run the fit check for your card.


| Source | Used for | Date |
|---|---|---|
| Inkling 2 Mini, see models/inkling.md | Parameters, 53 GB, 20 GB, 22 GB and 25.7 GiB | 28 Nov 2026 |
| Muse Glimmer, see models/glimmer.md | 56 GB and 21 GB | 28 Nov 2026 |
| Gemma 4, see models/gemma.md | 17.5 GB and 69.9 GB | 28 Nov 2026 |
