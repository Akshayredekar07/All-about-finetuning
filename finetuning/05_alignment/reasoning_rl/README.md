# **Reasoning RL Projects**

GRPO, RLVR, DAPO, Dr.GRPO — online RL with verifiable rewards.

**Notes:** `../notes/04-grpo.md`, `../notes/05-reasoning-rl.md`
**Roadmap:** §4-6, Labs 3-4

## **Labs**

| Lab | What | Cost |
|---|---|---|
| Lab 3: GRPO on GSM8K | Verifiable math reward, G=8, track reward/variance/length/KL | ~$10-25 |
| Lab 4: Reward-Hacking Audit | Find 20 prompts where model gets right answer for wrong reason | free |

## **Project idea: GRPO on SQL execution**

Use SQL execution as the verifiable reward:

1. Prompt: natural language question + database schema
2. Rollouts: G=8 SQL queries sampled from the SFT model
3. Reward: 1.0 if query executes without error and returns non-empty result, 0.0 otherwise
4. Partial credit: fraction of test cases passed
5. Train GRPO, track reward curve + variance + length + KL

**Reward function:**
```python
def sql_reward(completions, db_path, **kwargs):
    rewards = []
    for completion in completions:
        sql = extract_sql(completion)
        try:
            result = execute_sql(sql, db_path)
            rewards.append(1.0 if result else 0.5)  # partial credit for valid-but-empty
        except Exception:
            rewards.append(0.0)
    return rewards
```