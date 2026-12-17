"""Independent input, cost and execution checks for the ablations."""
import numpy as np
import pandas as pd
import pytest
import torch

from lwtt.ablations import bird_weights, train_one
from lwtt.gates import gate_costs, inputs
from lwtt.models import BirdHeads, FrozenEncoder, deterministic
from lwtt.routing import conditional, replay
from lwtt.variants import HISTORY, HIDDEN, MLP, VARIANTS, VariantGate, costs, features, widths


def test_bird_balance_and_boundaries():
    birds = np.array([0, 1, 0, 0])
    w = bird_weights(birds)[birds]
    assert w.sum() == pytest.approx(4)
    assert w[birds == 0].sum() == w[birds == 1].sum()
    with pytest.raises(ValueError):
        bird_weights(np.zeros(12, dtype=int))
    with pytest.raises(ValueError, match="gate_fit"):
        train_one("balanced", "gain", "early", 0, np.ones((599, 129)),
                  pd.DataFrame(dict(partition=["gate_fit"] * 598 + ["threshold_select"])))


def test_ordered_history_and_logit_inputs():
    first, early, middle = (torch.full((2, d), float(d)) for d in [64, 128, 256])
    a, b = torch.tensor([-5., 0.]), torch.tensor([2., -3.])
    assert features("logits", early, a).tolist() == [[-5, 5], [0, 0]]
    assert features("logits", middle, b, a).tolist() == [[2, 2, -5, 1], [-3, 3, 0, 1]]
    x = features("history", early, a, None, first)
    y = features("history_mlp", middle, b, a, first, early)
    assert x.shape == (2, 193) and y.shape == (2, 451)
    torch.testing.assert_close(y, torch.cat((first, early, inputs(middle, b, a)), dim=1))
    with pytest.raises(ValueError, match="history"):
        features("history", early, a, None, first, middle)
    with pytest.raises(ValueError, match="history"):
        features("logits", early, a, None, first)


def test_trajectory_and_cost():
    early, middle = torch.tensor([-5., 5.]), torch.tensor([3., 3.])
    x = features("trajectory", torch.zeros(2, 256), middle, early)
    p = torch.sigmoid(torch.tensor(5.)).item()
    delta = torch.sigmoid(torch.tensor(3.)).item() - p
    np.testing.assert_allclose(x[:, -5:], [[5, delta, 8, p, 1], [5, delta, 2, 0, 0]], atol=1e-6)
    for p in ("gain", "correctness"):
        base = gate_costs(p)
        assert costs("balanced", p) == base
        assert costs("trajectory", p)["routed"]["early"] == base["routed"]["early"]
        factor = 2 * (3 if p == "gain" else 1)
        assert costs("trajectory", p)["routed"]["middle"] - base["routed"]["middle"] == 13 + 4 * factor
        assert costs("history", p)["routed"]["final"] - base["routed"]["final"] == 64*56**2 + 256*factor


def random_gate(variant, name, d, policy):
    sizes = [d] + ([HIDDEN] if variant in MLP else []) + [3 if policy == "gain" else 1]
    layers = [dict(weight=(torch.randn(b, a) * .03).tolist(), bias=[0.] * b)
              for a, b in zip(sizes, sizes[1:])]
    return VariantGate(dict(variant=variant, exit=name, policy=policy, layers=layers))


@pytest.mark.parametrize("variant", VARIANTS)
def test_exit_local_live_scores(variant):
    deterministic()
    encoder, heads = FrozenEncoder(pretrained=False), BirdHeads().eval()
    images = torch.randn(12, 3, 224, 224)
    b = encoder.backbone
    with torch.inference_mode():
        first = b.avgpool(b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(images)))))).flatten(1)
        x = encoder(images)
        z = heads(x)
        for policy in ("correctness", "gain"):
            gates = [random_gate(variant, name, d, policy)
                     for name, d in zip(("early", "middle"), widths(variant))]
            past = (first,) if variant in HISTORY else ()
            scores = torch.stack([gates[0](x[0], z[:, 0], None, *past),
                                  gates[1](x[1], z[:, 1], z[:, 0], *((first, x[0]) if past else ()))], 1).numpy()
            a = np.median(scores[:, 0])
            bcut = np.median(scores[scores[:, 0] < a, 1])
            expected = replay(scores, a, bcut)
            assert np.bincount(expected).tolist() == [6, 3, 3]
            actual, logits = conditional(encoder, heads, images, a, bcut, gates)
            np.testing.assert_array_equal(actual, expected)
            torch.testing.assert_close(logits, z[np.arange(12), expected], atol=3e-5, rtol=1e-4)
