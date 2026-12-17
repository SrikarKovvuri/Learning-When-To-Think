"""Exit-local logistic gates and their cumulative inference costs."""
import torch
from torch import nn

from .costs import ledger
from .models import DIMS, EXITS

POLICIES = ("correctness", "gain")
WIDTHS = (DIMS[0] + 1, DIMS[1] + 3)


def inputs(pooled, current, previous=None):
    parts = [pooled, current.abs()[:, None]]
    if previous is not None:
        disagree = (previous >= 0) != (current >= 0)
        parts.extend([previous[:, None], disagree[:, None]])
    return torch.cat(parts, dim=1).double()


def targets(policy, current_correct, final_correct):
    if policy == "correctness":
        return current_correct.astype(int)
    if policy == "gain":
        return final_correct.astype(int) - current_correct.astype(int)
    raise ValueError(policy)


def gate_costs(policy):
    base = ledger()
    if policy not in POLICIES:
        raise ValueError(policy)
    # Fold standardization into weights. Charge abs, 3 middle comparisons, and threshold.
    # Sigmoid costs 4. Stable 3-way softmax costs 2 max, 3 subtract, 3 exp,
    # 2 add, 3 divide. Net gain and conversion to stop score cost 3 more.
    outputs, scoring = (1, 4) if policy == "correctness" else (3, 16)
    decision = [2 + 3 * i + 2 * d * outputs + scoring for i, d in enumerate(WIDTHS)]
    routed = {}
    for i, name in enumerate(EXITS):
        n = min(i + 1, 2)
        routed[name] = base["confidence"][name] - n * base["confidence_decision"] + sum(decision[:n])
    return dict(decision=decision, routed=routed, reference=base["reference"])


class Gate(nn.Module):
    """Portable float64 inference from a JSON checkpoint with folded scaling."""

    def __init__(self, state):
        super().__init__()
        self.policy = state["policy"]
        self.exit = state["exit"]
        i = EXITS[:2].index(self.exit)
        costs = gate_costs(self.policy)["routed"]
        self.factor = 0.5 * (costs["final"] - costs["middle"]) / (costs["final"] - costs[self.exit])
        self.register_buffer("weight", torch.tensor(state["weight"], dtype=torch.float64))
        self.register_buffer("bias", torch.tensor(state["bias"], dtype=torch.float64))
        k = 3 if self.policy == "gain" else 1
        if self.weight.shape != (k, WIDTHS[i]) or self.bias.shape != (k,):
            raise ValueError("Wrong gate shape")

    def probabilities(self, x):
        z = nn.functional.linear(x, self.weight, self.bias)
        if self.policy == "correctness":
            return z.sigmoid()
        return z.softmax(dim=1)  # harm, unchanged, fix

    def forward(self, pooled, current, previous=None):
        p = self.probabilities(inputs(pooled, current, previous))
        if self.policy == "correctness":
            return p[:, 0]
        # Larger expected improvement per extra operation means less incentive to stop.
        return 0.5 - self.factor * (p[:, 2] - p[:, 0])
