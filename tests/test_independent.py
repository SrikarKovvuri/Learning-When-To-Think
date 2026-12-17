import torch

from lwtt import independent
from lwtt.models import DIMS, EXITS, deterministic
from lwtt.train_heads import epoch, make_training


def test_patience_and_independent_refit(monkeypatch):
    deterministic()
    cfg = dict(max_epochs=6, patience=2, learning_rate=.01, weight_decay=.01, head_batch_size=8)
    xs = tuple(torch.randn(16, d) for d in DIMS)
    y = torch.arange(16).remainder(2).float()
    sample = (xs, y, y.long())
    # Plateaus count against patience, and the last head is still improving at the limit.
    curves = iter([(1, 3, 6), (1, 2, 5), (2, 1, 4), (0, 2, 3), (0, 3, 2), (0, 0, 1)])
    def scripted(*args):
        return {name: {"bce": value, "accuracy": .5} for name, value in zip(EXITS, next(curves))}
    monkeypatch.setattr(independent, "evaluate", scripted)
    selected, durations, stops, _ = independent.run_epochs(2, cfg, sample, holdout=sample)
    assert tuple(durations.values()) == (1, 3, 6)
    assert tuple(stops.values()) == (3, 5, 6)
    refit, _, _, _ = independent.run_epochs(2, cfg, sample, durations=durations)
    # Compare to an uninterrupted optimizer at each head's actual chosen epoch.
    model, opt, rng = make_training(2, cfg)
    for step in range(1, 7):
        epoch(model, opt, xs, y, 8, rng)
        for i, name in enumerate(EXITS):
            if durations[name] == step:
                for saved in (selected, refit):
                    torch.testing.assert_close(saved.heads[i](xs[i]), model.heads[i](xs[i]), rtol=0, atol=0)
