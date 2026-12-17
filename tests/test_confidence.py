import numpy as np
import pytest
import torch
from torch import nn

from lwtt.costs import ledger
from lwtt.models import BirdHeads, FrozenEncoder, confidence, deterministic
from lwtt.routing import conditional, replay
from lwtt.sweep import choose, metrics, thresholds


def test_endpoint_and_equality_semantics():
    scores = np.array([[1., .6], [.8, .7], [.7, .9], [.5, .6]])
    assert replay(scores, .8, .9).tolist() == [0, 0, 1, 2]
    assert replay(scores, 0, 2).tolist() == [0] * 4
    assert replay(scores, 2, 0).tolist() == [1] * 4
    assert replay(scores, 2, 2).tolist() == [2] * 4
    assert len(thresholds(np.ones(10))) == 3


def test_selection_excludes_overbudget_and_breaks_ties():
    rows = [dict(accuracy=a, compute=c, early=e, middle=m)
            for a, c, e, m in [(1, .91, 1, 1), (.8, .9, .5, .7), (.8, .89, .8, .9),
                                (.8, .89, .8, .7), (.7, .8, .9, .9)]]
    assert choose(rows, .9) == rows[3]
    with pytest.raises(ValueError):
        choose(rows, .6)


def test_class_balanced_gap_and_cumulative_compute():
    # Imbalanced class frequencies should affect raw accuracy but not the group gap.
    routes = np.array([0, 0, 1, 2, 2])
    correct = np.eye(3, dtype=bool)[routes]
    correct[[1, 2, 3]] = False
    result = metrics(routes, correct, np.array([0, 0, 1, 2, 3]), [2, 5, 9], 9)
    assert result["accuracy"] == .4
    assert result["gap"] == .75
    assert result["compute"] == pytest.approx(27 / 45)


def test_conditional_skips_work_and_matches_replay():
    deterministic()
    encoder, heads = FrozenEncoder(pretrained=False), BirdHeads().eval()
    images = torch.randn(12, 3, 224, 224)
    with torch.no_grad():
        logits = heads(encoder(images))
        scores = confidence(logits[:, :2]).numpy()
    early = np.median(scores[:, 0])
    middle = np.median(scores[scores[:, 0] < early, 1])
    observed = []
    for layer in (encoder.backbone.layer3, encoder.backbone.layer4):
        layer.register_forward_pre_hook(lambda module, args: observed.append(len(args[0])))
    conditional(encoder, heads, images, 0., 0.)
    assert observed == []
    routes, actual = conditional(encoder, heads, images, early, middle)
    expected = replay(scores, early, middle)
    assert observed == [6, 3]
    np.testing.assert_array_equal(routes.numpy(), expected)
    torch.testing.assert_close(actual, logits[np.arange(12), expected], atol=1e-5, rtol=1e-4)


def test_operation_counts_with_forward_hooks():
    deterministic()
    model, heads = FrozenEncoder(pretrained=False), BirdHeads().eval()
    counts = []
    def count(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            counts.append(2 * output.numel() * module.weight[0].numel())
        elif isinstance(module, nn.BatchNorm2d):
            counts.append(2 * output.numel())
        elif isinstance(module, nn.MaxPool2d):
            counts.append(8 * output.numel())
        elif isinstance(module, nn.ReLU):
            counts.append(output.numel())
        elif isinstance(module, nn.AdaptiveAvgPool2d):
            counts.append(inputs[0].numel())
        elif isinstance(module, nn.Linear):
            counts.append(2 * module.in_features)
    for module in [*model.modules(), *heads.modules()]:
        module.register_forward_hook(count)
    for layer in (model.backbone.layer1, model.backbone.layer2, model.backbone.layer3, model.backbone.layer4):
        for block in layer:
            block.register_forward_hook(lambda m, x, y: counts.append(y.numel()))
    for i, (name, limits) in enumerate(zip(("early", "middle", "final"), [(0, 0), (2, 0), (2, 2)])):
        counts.clear()
        conditional(model, heads, torch.zeros(1, 3, 224, 224), *limits)
        assert sum(counts) + 6 * min(i+1, 2) + 1 == ledger()["confidence"][name]
    counts.clear()
    heads.heads[-1](model.backbone(torch.zeros(1, 3, 224, 224)))
    assert sum(counts) + 1 == ledger()["reference"]
