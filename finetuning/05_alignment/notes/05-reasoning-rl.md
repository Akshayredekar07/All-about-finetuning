# **05 — Reasoning RL: RLVR, GRPO Variants, and Verifier Design**

## **RLVR: RL from Verifiable Rewards**

When the reward is programmatically checkable, skip the learned reward model entirely. DeepSeek-R1-Zero used rule-based accuracy rewards for math and code.

**Verifiable rewards:** math answer correctness, code passing tests, format compliance, SQL executing without error.

**Learned rewards:** a neural reward model trained on human preferences. Gameable — the model learns to exploit the reward model's blind spots.

## **The verifier is the actual algorithm**

A weak verifier trains a model to exploit the verifier, not to solve the task.

```python
# Math verifier
def math_verifier(response: str, ground_truth: str) -> float:
    extracted = extract_answer(response)  # parse \boxed{} or final line
    return 1.0 if extracted == ground_truth else 0.0

# Code verifier — partial credit matters
def code_verifier(response: str, test_cases: list) -> float:
    code = extract_code_block(response)
    passed = run_tests(code, test_cases)
    return len(passed) / len(test_cases)  # partial credit

# Format verifier
def format_verifier(response: str) -> float:
    has_think = "<think>" in response and "</think>" in response
    has_answer = "<answer>" in response
    return 0.2 * has_think + 0.8 * has_answer
```

**Partial credit on code is worth the effort.** Binary pass/fail on a 200-test suite produces a reward gradient so sparse that most groups have zero variance — and GRPO cannot learn from a group where every sample scores identically.

## **GRPO family variants** (roadmap §5.1)

| Method | Key innovation | Use when |
|---|---|---|
| GRPO | Group-relative advantage, no critic | General RLVR |
| DAPO | Clip-higher + dynamic sampling + token-level loss + overlong reward shaping | Long chain-of-thought |
| Dr.GRPO | Removes std normalization and KL | Sparse rewards |
| GSPO | Sequence-level importance ratios | MoE training (token-level ratios destabilize expert routing) |
| GRPO-λ | Critic-free TD learning with eligibility traces | Math/code; claims 30-40% over GRPO |
| SAPO | Soft adaptive gate replacing hard clipping | Off-policy drift in long runs |

## **Configuring variants in TRL**

TRL implements variants through two arguments:

```python
from trl import GRPOConfig

# GSPO = sequence-level importance sampling + grpo loss
training_args = GRPOConfig(
    importance_sampling_level="sequence",  # GSPO
    loss_type="grpo",
    beta=0.0,             # GSPO sets KL to zero
    epsilon=3e-4,
    epsilon_high=4e-4,
    steps_per_generation=4,
)

# Other loss types: "grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo", "luspo", "vespo"
# There is NO "gspo" loss_type — GSPO is importance_sampling_level="sequence" + loss_type="grpo"
```

**Warning:** combining `importance_sampling_level="sequence"` with `bnpo`, `dr_grpo`, `dapo`, or `cispo` re-weights sequences by completion length instead of optimizing the per-sequence objective.

## **Reward hacking: detection and mitigation**

**Signature:** reward curve rises while within-group variance collapses and completion length explodes. This is hacking, not learning.

```python
# Track every N steps:
#   - mean reward per group
#   - within-group reward variance (falls to zero on collapse)
#   - mean completion length (rises on length inflation)
#   - KL divergence from reference (rises on drift)
```

**Mitigations, in order of impact:**

1. Hold out a verifier variant the model never trains against
2. Check partial credit correlates with tests passed, not code length
3. Log reward distribution per group — zero variance means no gradient (usually a formatting bug)
4. Audit highest-reward trajectories by hand every few hundred steps
5. Switch to rule-based RLVR or add a KL drift constraint

## **RL algorithm selection** (roadmap §4.9)

| Task | Algorithm |
|---|---|
| Reasoning with verifiable reward | GRPO (or DAPO/Dr.GRPO) |
| General chat alignment with preference data | DPO (or KTO/SimPO) |
| Output quality from human feedback (legacy) | PPO (use verl/OpenRLHF, not TRL) |
| Long CoT on SFT-seeded model | GRPO with iterative SFT merges |
| Reward hacking detected | Rule-based RLVR + KL constraint |