"""Parallel gate ablations. Fit on gate_fit, sweep on threshold_select, never read test images."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.optimize import OptimizeWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .common import ROOT, config, read_json, save_json, sha256
from .gates import POLICIES, targets
from .history import load_history, PATH as HISTORY_PATH
from .models import EXITS, deterministic
from .routing import replay
from .sweep_gates import REPORT, grid_search, read
from .train_gates import CS, local_features, verified_data
from .variants import HIDDEN, HISTORY, MLP, VARIANTS, VariantGate, costs, features

OUT = ROOT / "reports/ablations"
DEST = ROOT / "artifacts/ablations"
ALPHAS = (100., 30., 10., 1., .1)


def matrix(variant, data, cache, history, name):
    past = []
    if variant in HISTORY:
        ids = data.feature_row.to_list()
        past.append(history[ids])
        if name == "middle":
            past.append(cache["early"][ids])
    x = features(variant, *local_features(data, cache, name), *past)
    if not torch.isfinite(x).all():
        raise ValueError("Invalid gate inputs")
    return x.numpy()


def bird_weights(birds):
    n = np.bincount(birds, minlength=2)
    if n.min() == 0:
        raise ValueError("Missing bird class")
    return len(birds) / (2. * n)


def fit_model(x, y, birds, variant, name, seed, parameter):
    scale = StandardScaler().fit(x)
    if name == "middle":
        scale.mean_[-1], scale.scale_[-1] = 0., 1.
    if variant in MLP:
        # Smooth hidden units keep the small full-batch L-BFGS fits differentiable.
        model = MLPClassifier(hidden_layer_sizes=(HIDDEN,), activation="logistic", solver="lbfgs",
                              random_state=seed, alpha=parameter, max_iter=5000, tol=1e-5)
        model.fit(scale.transform(x), y)
    else:
        weights = bird_weights(birds)[birds] if variant == "balanced" else None
        model = LogisticRegression(C=parameter, max_iter=2000, tol=1e-8)
        model.fit(scale.transform(x), y, sample_weight=weights)
    if np.max(model.n_iter_) >= model.max_iter:
        raise RuntimeError(f"Did not converge: {variant} {seed} {name} {parameter}")
    return scale, model


def serialize(scale, model):
    if isinstance(model, MLPClassifier):
        layers = list(zip([w.T for w in model.coefs_], model.intercepts_, strict=True))
    else:
        layers = [(model.coef_, model.intercept_)]
    w, b = layers[0]
    w = w / scale.scale_
    layers[0] = w, b - w @ scale.mean_
    return [dict(weight=w.tolist(), bias=b.tolist()) for w, b in layers]


def train_one(variant, policy, name, seed, x, fit):
    if len(fit) != 599 or not fit.partition.eq("gate_fit").all() or len(x) != len(fit):
        raise ValueError("Only gate_fit is allowed")
    y = targets(policy, fit[name + "_correct"].to_numpy(), fit.final_correct.to_numpy())
    birds = fit.y.to_numpy(dtype=int)
    labels, counts = np.unique(y, return_counts=True)
    if labels.tolist() != ([0, 1] if policy == "correctness" else [-1, 0, 1]) or counts.min() < 3:
        raise ValueError("Insufficient target classes")
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y))
    grid = ALPHAS if variant in MLP else CS
    losses = []
    for value in grid:
        oof = np.empty((len(y), len(labels)))
        weights = np.ones(len(y))
        for train, valid in folds:
            scale, model = fit_model(x[train], y[train], birds[train], variant, name, seed, value)
            oof[valid] = model.predict_proba(scale.transform(x[valid]))
            if variant == "balanced":
                weights[valid] = bird_weights(birds[train])[birds[valid]]
        losses.append(log_loss(y, oof, sample_weight=weights, labels=labels))
    best = grid[int(np.argmin(losses))]
    scale, model = fit_model(x, y, birds, variant, name, seed, best)
    state = dict(variant=variant, policy=policy, exit=name, seed=seed, classes=labels.tolist(),
                 counts=counts.tolist(), parameter="alpha" if variant in MLP else "C",
                 grid=list(grid), losses=losses, selected=best, layers=serialize(scale, model))
    p = VariantGate(state).probabilities(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(p, model.predict_proba(scale.transform(x))[:, -p.shape[1]:],
                               atol=1e-10, rtol=1e-10)
    return state


def provenance(seed):
    return dict(seed=seed, history_sha256=sha256(HISTORY_PATH),
                manifest_sha256=sha256(ROOT / f"manifests/seed_{seed}.json"),
                traces_sha256=sha256(REPORT / "traces.json"))


def train_seed(seed, matrices, fit, pool):
    # Every variant enters the work queue before the next exit or objective.
    futures = {}
    for name, policy, variant in product(EXITS[:2], POLICIES, VARIANTS):
        job = pool.submit(train_one, variant, policy, name, seed, matrices[variant, name], fit)
        futures[job] = (variant, policy, name)
    states = {}
    for job in as_completed(futures):
        key = futures[job]
        states[key] = job.result()
        print(seed, *key, states[key]["selected"], flush=True)
    return [states[key] for key in sorted(states)]


def reload(seed):
    record = read_json(DEST / f"seed_{seed}.json")
    if record["source"] != provenance(seed):
        raise ValueError("Wrong gate sources")
    gates = {(g["variant"], g["policy"], g["exit"]): VariantGate(g) for g in record["gates"]}
    if (set(gates) != set(product(VARIANTS, POLICIES, EXITS[:2])) or len(record["gates"]) != len(gates)
            or any(g["seed"] != seed for g in record["gates"])):
        raise ValueError("Incomplete gate checkpoint")
    return gates


def fingerprint():
    files = [OUT / f"{name}.csv" for name in ("selected", "caps", "scores", "grid")]
    files += [OUT / "operations.json", REPORT / "confidence_lock.json", ROOT / "reports/gates/lock.json"]
    files += [DEST / f"seed_{s}.json" for s in config()["seeds"]]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Refit and overwrite all ablation checkpoints")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    deterministic()
    torch.set_num_threads(1)
    limits = read("caps", REPORT)
    ledger = {v: {p: costs(v, p) for p in POLICIES} for v in VARIANTS}
    grid, selected, caps, scores = [], [], [], []
    history = None
    with warnings.catch_warnings(), threadpool_limits(limits=1), ThreadPoolExecutor(args.workers) as pool:
        warnings.filterwarnings("ignore", "^Unknown solver options: iprint$", OptimizeWarning)
        for seed, cache, fit, tune in verified_data():
            if history is None:
                history = load_history(cache, read_json(ROOT / "reports/feature_cache.json"))
            if args.train:
                matrices = {(v, n): matrix(v, fit, cache, history, n)
                            for v, n in product(VARIANTS, EXITS[:2])}
                states = train_seed(seed, matrices, fit, pool)
                save_json(DEST / f"seed_{seed}.json", dict(source=provenance(seed), gates=states))
            gates = reload(seed)
            correct = tune[[n + "_correct" for n in EXITS]].to_numpy(dtype=bool)
            for v, p in product(VARIANTS, POLICIES):
                z = []
                for n in EXITS[:2]:
                    gate = gates[v, p, n]
                    x = torch.from_numpy(matrix(v, tune, cache, history, n))
                    z.append(gate.stop_score(x).numpy())
                z = np.column_stack(z)
                scores.append(pd.DataFrame(dict(variant=v, seed=seed, policy=p, image_id=tune.image_id,
                                                early=z[:, 0], middle=z[:, 1])))
                result = grid_search(seed, p, z, correct, tune.group.to_numpy(),
                                     limits[limits.seed == seed], costs=ledger[v][p])
                for point in result[1]:
                    raw = replay(z, point["early"], point["middle"])
                    live = replay(z, point["live_early"], point["live_middle"])
                    np.testing.assert_array_equal(raw, live)
                for rows, dest in zip(result, (grid, selected, caps), strict=True):
                    dest.extend(dict(variant=v, **r) for r in rows)
            print(f"Verified seed {seed}", flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, rows in [("grid", grid), ("selected", selected), ("caps", caps), ("scores", pd.concat(scores))]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
    save_json(OUT / "operations.json", ledger)
    save_json(OUT / "lock.json", dict(files=fingerprint(), partition="threshold_select",
                                       comparison=">=", thresholds=["live_early", "live_middle"]))
    print(f"{len(grid)} candidates, {len(selected)} distinct winners, {len(caps)} assignments")


if __name__ == "__main__":
    main()
