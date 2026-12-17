import pytest
import torch

from lwtt.costs import ledger
from lwtt.demo import run_route
from lwtt.demo_video import DURATIONS
from lwtt.models import BirdHeads, FrozenEncoder, deterministic


def test_demo_reports_only_visited_stages():
    deterministic()
    encoder = FrozenEncoder(pretrained=False)
    heads = BirdHeads().eval()
    x = torch.zeros(3, 224, 224)
    costs = ledger()["confidence"]
    for thresholds, last in [((0, 2), "early"), ((2, 0), "middle"), ((2, 2), "final")]:
        result = run_route(encoder, heads, x, thresholds, None, costs)
        assert result["operations"] == costs[last]
        assert result["stages"][-1]["exit"] == last
        assert all("score" in s for s in result["stages"] if s["exit"] != "final")
        assert all(not head._forward_hooks for head in heads.heads)
    assert 2 * sum(DURATIONS) == pytest.approx(30)
