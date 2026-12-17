from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lwtt.ablation_report import check_grid, route, summarize, summary


def test_ablations_replay_and_recoverable_errors():
    scores = np.array([[.7, .4], [.5, .9], [.2, .8], [.3, .7], [.6, .5]])
    idx = route(scores, SimpleNamespace(early=.7, middle=.8))
    assert idx.tolist() == [0, 1, 1, 2, 2]
    correct = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=bool)
    metrics = summarize(idx, correct, np.array([2, 5, 10]), 10)
    assert metrics["compute"] == (2 + 2 * 5 + 2 * 10) / 50
    assert metrics["accuracy"] == 2 / 5
    assert metrics["fixed_vs_early"] == metrics["introduced_vs_early"] == 2
    assert metrics["recoverable_early"] == 2
    assert metrics["missed_at_early"] == metrics["missed_at_middle"] == metrics["would_spoil_at_final"] == 1


def test_rates_average_over_seeds_but_counts_sum():
    frame = pd.DataFrame({"group": ["a", "a"], "n": [2, 4], "accuracy": [1., 0.]})
    row = summary(frame, ["group"], ["accuracy"], ["n"]).iloc[0]
    assert row.n == 6 and row.accuracy == .5


def test_grid_requires_coverage_and_lexical_tie_break():
    rows = [(a, b, 1., .5 if a < 2 else (.75 if b < 2 else 1.)) for a in (0, .5, 2) for b in (0, .5, 2)]
    grid = pd.DataFrame(rows, columns=["early", "middle", "accuracy", "compute"])
    args = (np.full((2, 2), .5), np.ones((2, 3), dtype=bool), np.array([2, 3, 4]), 4)
    best = pd.DataFrame([dict(early=0., middle=0., cap=1.)])
    check_grid(grid, best, *args)
    with pytest.raises(AssertionError):
        check_grid(grid, best.assign(middle=.5), *args)
    with pytest.raises(AssertionError):
        check_grid(grid.iloc[:-1], best, *args)
