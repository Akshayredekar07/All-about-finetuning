"""DPO loss written out by hand. Run this file to check the worked example."""

import torch
import torch.nn.functional as F


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1):
    # Inputs are summed answer log-probabilities of shape (batch,)
    delta = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)
    return -F.logsigmoid(beta * delta).mean()


def main():
    values = [torch.tensor([v], dtype=torch.float64) for v in (-14.0, -13.0, -15.0, -12.5)]
    loss = dpo_loss(*values).item()
    assert abs(loss - 0.620957) < 1e-5
    print(f"loss: {loss:.4f}")


if __name__ == "__main__":
    main()
