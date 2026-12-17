"""Exit-local inputs and inference costs for the six gate ablations."""
import torch
from torch import nn

from .gates import WIDTHS, gate_costs, inputs
from .models import EXITS

VARIANTS = ("logits", "balanced", "history", "trajectory", "mlp", "history_mlp")
HISTORY = ("history", "history_mlp")
MLP = ("mlp", "history_mlp")
HIDDEN = 16


def widths(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant == "logits":
        return (2, 4)
    if variant in HISTORY:
        return (WIDTHS[0] + 64, WIDTHS[1] + 64 + 128)
    if variant == "trajectory":
        return (WIDTHS[0], WIDTHS[1] + 4)
    return WIDTHS


def features(variant, pooled, current, previous=None, *history):
    """Keep the binary switch last so that it bypasses standardization."""
    i = int(previous is not None)
    if len(history) != (1 + i if variant in HISTORY else 0):
        raise ValueError("Unexpected feature history")
    if variant == "logits":
        pooled = current[:, None]
    x = inputs(pooled, current, previous)
    if history:
        x = torch.cat([*history, x], dim=1)
    if variant == "trajectory" and previous is not None:
        prev = previous.double()
        mag = prev.abs()
        p = mag.sigmoid()
        delta = x[:, -3].sigmoid() - p
        extra = torch.stack([mag, delta, (current.double() - prev).abs(), p * x[:, -1]], dim=1)
        x = torch.cat([x[:, :-1], extra, x[:, -1:]], dim=1)
    if x.shape[1] != widths(variant)[i]:
        raise ValueError("Incorrect feature width")
    return x


def costs(variant, policy):
    # Replace the original decision costs but keep the same backbone, heads and output comparison.
    base = gate_costs(policy)
    k = 3 if policy == "gain" else 1
    added = []
    for i, d in enumerate(widths(variant)):
        linear = 2 * d * k
        if variant in MLP:
            linear = 2 * d * HIDDEN + 4 * HIDDEN + 2 * HIDDEN * k
        delta = linear - 2 * WIDTHS[i] * k
        if i == 0 and variant in HISTORY:
            delta += 64 * 56 * 56  # one extra global average pool, retained on continuation
        if i == 1 and variant == "trajectory":
            delta += 13  # abs, two sigmoids, subtraction, absolute difference and product
        added.append(delta)
    decisions = [v + a for v, a in zip(base["decision"], added, strict=True)]
    routed = {name: base["routed"][name] + sum(added[:i+1]) for i, name in enumerate(EXITS)}
    return dict(decision=decisions, routed=routed, reference=base["reference"])


class VariantGate(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.variant = state["variant"]
        self.history = self.variant in HISTORY
        self.policy = state["policy"]
        self.exit = state["exit"]
        routed = costs(self.variant, self.policy)["routed"]
        self.factor = .5 * (routed["final"] - routed["middle"]) / (routed["final"] - routed[self.exit])
        n_in = widths(self.variant)[EXITS[:2].index(self.exit)]
        n_out = 3 if self.policy == "gain" else 1
        dims = [n_in, HIDDEN, n_out] if self.variant in MLP else [n_in, n_out]
        self.depth = len(dims) - 1
        if len(state["layers"]) != self.depth:
            raise ValueError("Unexpected network depth")
        for j, layer in enumerate(state["layers"]):
            w = torch.tensor(layer["weight"], dtype=torch.float64)
            b = torch.tensor(layer["bias"], dtype=torch.float64)
            if w.shape != (dims[j+1], dims[j]) or b.shape != (dims[j+1],):
                raise ValueError("Unexpected weight shape")
            self.register_buffer(f"w{j}", w)
            self.register_buffer(f"b{j}", b)

    def probabilities(self, x):
        z = nn.functional.linear(x, self.w0, self.b0)
        if self.depth == 2:
            z = nn.functional.linear(z.sigmoid(), self.w1, self.b1)
        return z.sigmoid() if self.policy == "correctness" else z.softmax(dim=1)

    def stop_score(self, x):
        p = self.probabilities(x)
        if self.policy == "correctness":
            return p[:, 0]
        return .5 - self.factor * (p[:, 2] - p[:, 0])

    def forward(self, pooled, current, previous=None, *history):
        return self.stop_score(features(self.variant, pooled, current, previous, *history))
