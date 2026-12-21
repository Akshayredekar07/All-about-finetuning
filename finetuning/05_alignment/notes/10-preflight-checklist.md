# **10 — Pre-Flight Checklist and Acceptance Gate**

## **Pre-flight questions** (roadmap §14)

Answer these before starting any alignment run:

### **LoRA/PEFT (from Stage 04)**

- [ ] State the LoRA forward pass in one equation.
- [ ] What is the default LoRA config (r, α, target_modules, lr)?
- [ ] How much memory does QLoRA save vs full FT on a 70B model?
- [ ] When do you use full fine-tuning instead of LoRA?
- [ ] What is DoRA? When does it beat LoRA?

### **Preference optimization**

- [ ] What does DPO optimize? Why is it "direct"?
- [ ] Compare DPO, IPO, KTO, SimPO, ORPO. When does each win?
- [ ] What is the Bradley-Terry assumption?
- [ ] Why does Z(x) cancel in the DPO derivation?
- [ ] What is the reference model under PEFT?

### **RL / GRPO**

- [ ] What is GRPO? Why does it beat PPO for reasoning?
- [ ] What is RLVR? Name two examples of verifiable rewards.
- [ ] How does group-relative advantage work?
- [ ] What happens when all rollouts in a group get the same reward?
- [ ] What is reward hacking? How do you detect it?

### **Pipeline**

- [ ] State the consensus pipeline (SFT → DPO/GRPO → merge → serve).
- [ ] Which TRL trainers are stable, and which were removed?

## **Acceptance gate** (roadmap §15)

Every alignment project must produce:

- [ ] A DPO run with held-out win rate (IFEval, AlpacaEval 2.0, or Arena-Hard-Auto)
- [ ] A GRPO run with held-out accuracy gain + logged reward, variance, length, and KL curves
- [ ] Capability regression table filled in for both runs
- [ ] Format compliance measured (≥95% for GRPO)
- [ ] Hard-negative rate of preference data above 20%
- [ ] A written paragraph per run explaining what went wrong, not just what improved

## **Capability regression table** (roadmap §11)

Every alignment run reports this, whether or not it flatters the result:

| Benchmark | SFT | SFT + DPO | SFT + GRPO | Acceptable delta |
|---|---|---|---|---|
| MMLU | | | | < 1% (DPO), < 3% (GRPO) |
| IFEval | | | | no drop |
| GSM8K / HumanEval | | | | no drop |
| Domain held-out | | | | must rise |
| Format compliance | | | | ≥95% after GRPO |
| Mean completion length | | | | flat, unless intended |