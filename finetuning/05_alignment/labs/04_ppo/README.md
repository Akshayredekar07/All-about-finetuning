# PPO Lab — Tiny RLHF from Scratch

PPO was removed from TRL. GRPO replaced it for reasoning. But PPO is the ancestor — understanding it deeply makes GRPO make sense. This lab makes PPO accessible on consumer hardware.

**Notes:** `../notes/04-grpo.md` (PPO vs GRPO), `../notes/01-why-alignment.md` (three signals), `../notes/09-pitfalls.md`
**Roadmap:** §4.2 (PPO), §4.3 (GRPO)

## Labs

| Lab | What | Cost |
|---|---|---|
| Lab 1: Tiny PPO from scratch | Four models (policy, reference, reward, critic) on a ~500K param character-level GPT. Full PPO loop in PyTorch, runs on CPU. | free |

## The Four Models

| Model | Role | Trainable? |
|---|---|---|
| **Policy** (actor) | Generates responses, updated by PPO | Yes |
| **Reference** | Frozen copy of initial policy, used for KL penalty | No |
| **Reward** | Scores responses (rule-based or learned) | No (rule-based) |
| **Critic** (value) | Predicts expected reward, used for advantage estimation | Yes |

At 7B scale this is ~28 GB minimum. At 500K parameters, it fits in CPU cache.

## Key Concepts Covered

- **Clipped surrogate objective** — prevents destructive large updates
- **GAE (Generalized Advantage Estimation)** — balances bias vs variance in advantage estimates
- **KL penalty** — keeps policy close to reference model
- **Entropy bonus** — encourages exploration
- **Value loss** — trains the critic

## References

- Schulman et al., 2017, PPO: https://arxiv.org/abs/1707.06347
- Schulman et al., 2015, GAE: https://arxiv.org/abs/1506.02438
- Huang et al., 2022, 37 Implementation Details of PPO: https://arxiv.org/abs/2005.12729
- HuggingFace Deep RL PPO blog: https://huggingface.co/blog/deep-rl-ppo
- nanoGPT (Karpathy): https://github.com/karpathy/nanoGPT
