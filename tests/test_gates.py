import numpy as np
import pandas as pd
import pytest
import torch

from lwtt.costs import ledger
from lwtt.gates import Gate, WIDTHS, gate_costs, inputs, targets
from lwtt.models import BirdHeads, FrozenEncoder, deterministic
from lwtt.routing import conditional, replay
from lwtt.sweep_gates import stable_cut
from lwtt.compare import changes, paired_draws
from lwtt.train_gates import train, train_one


def test_exit_local_inputs():
    z = torch.tensor([-3., 3., 0., -3.])
    prev = torch.tensor([-5., -5., 5., 5.])
    early = inputs(torch.zeros(4, 128), prev)
    middle = inputs(torch.zeros(4, 256), z, prev)
    assert early.shape == (4, 129) and early[:, -1].tolist() == [5.] * 4
    assert middle.shape == (4, 259)
    assert middle[:, -3:].tolist() == [[3, -5, 0], [3, -5, 1], [0, 5, 0], [3, 5, 1]]


def test_quantile_cut_preserves_decisions_and_endpoints():
    values = np.array([.1, .1, .2, .2, .20000001, .8])
    for value in [0, 2, *values, .65]:
        cut = stable_cut(values, value)
        np.testing.assert_array_equal(values >= value, values >= cut)
        assert abs(cut - value) <= 1.000001e-6
    assert stable_cut(values, .8) < .8
    assert .2 < stable_cut(values, .20000001) < .20000001
    assert stable_cut(values, 0) == 0 and stable_cut(values, 2) == 2


def test_paired_outcomes_and_group_weighting():
    before = np.array([True, True, False, False, True])
    after = np.array([True, False, True, False, True])
    assert changes(before, after) == dict(n=5, fixed=1, introduced=1, both_correct=2, both_wrong=1)
    draws = paired_draws(np.ones((2, 5)), np.array([0, 1, 2, 3, 0]), np.column_stack([before, after]))
    np.testing.assert_allclose(draws[:, :, 0], .6)
    np.testing.assert_allclose(draws[:, :, 1], 0.)


def test_targets_and_fit_boundary():
    now, final = np.array([False, False, True, True]), np.array([False, True, False, True])
    assert targets("correctness", now, final).tolist() == [0, 0, 1, 1]
    assert targets("gain", now, final).tolist() == [0, 1, -1, 0]
    with pytest.raises(ValueError, match="gate_fit"):
        train(0, {}, pd.DataFrame({"partition": ["gate_fit"] * 598 + ["threshold_select"]}))


def test_net_gain_direction_and_cost():
    scores = []
    for name, width in zip(("early", "middle"), WIDTHS):
        w = torch.zeros(3, width)
        w[0, 0], w[2, 0] = -1, 1
        gate = Gate(dict(policy="gain", exit=name, weight=w.tolist(), bias=[0.] * 3))
        x = torch.zeros(3, width)
        x[:, 0] = torch.tensor([-1., 0., 1.])
        scores.append(gate(x[:, :128 if name == "early" else 256], x[:, -1],
                           None if name == "early" else x[:, -1]))
    assert scores[1][2] < scores[0][2] < 0.5 < scores[0][0] < scores[1][0]
    assert scores[0][1] == scores[1][1] == 0.5
    for policy in ("correctness", "gain"):
        costs = gate_costs(policy)
        for i, (name, cost) in enumerate(costs["routed"].items()):
            assert cost == ledger()["confidence"][name] + sum(d - 6 for d in costs["decision"][:i+1])


@pytest.mark.parametrize("policy", ["gain", "correctness"])
def test_trained_gates_replay_with_live_history(policy):
    deterministic()
    rng = np.random.default_rng(42)
    gates = []
    for name, width in zip(("early", "middle"), WIDTHS):
        x = rng.normal(size=(60, width))
        if name == "middle":
            x[:, -1] = x[:, -1] >= 0
        y = np.tile([-1, 0, 1] if policy == "gain" else [0, 1], 20 if policy == "gain" else 30)
        state = train_one(policy, name, 0, x, y)
        assert state["C"] == min(state["cv"], key=lambda row: row["log_loss"])["C"]
        gates.append(Gate(state))
    encoder, heads = FrozenEncoder(pretrained=False), BirdHeads().eval()
    images = torch.randn(12, 3, 224, 224)
    with torch.no_grad():
        features = encoder(images)
        z = heads(features)
        scores = torch.stack([gates[0](features[0], z[:, 0]),
                              gates[1](features[1], z[:, 1], z[:, 0])], dim=1).numpy()
    early = np.median(scores[:, 0])
    middle = np.median(scores[scores[:, 0] < early, 1])
    routes, logits = conditional(encoder, heads, images, early, middle, gates)
    expected = replay(scores, early, middle)
    assert np.bincount(expected).tolist() == [6, 3, 3]
    np.testing.assert_array_equal(routes.numpy(), expected)
    torch.testing.assert_close(logits, z[np.arange(12), expected], atol=1e-5, rtol=1e-4)
