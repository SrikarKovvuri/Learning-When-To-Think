"""Fit two independent pairs of logistic gates on validation gate_fit only."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from scipy.optimize import OptimizeWarning
from threadpoolctl import threadpool_limits

from .common import ROOT, config, read_json, save_json, sha256
from .data import metadata
from .extract import load_cache
from .gates import Gate, POLICIES, inputs, targets
from .independent import SETTINGS, partitions
from .models import EXITS, deterministic
from .sweep import selection_data
from .traces import REPORT, build_trace, checked_heads

DEST = ROOT / "artifacts/gates"
CS = (0.001, 0.01, 0.1, 1., 10.)
JOBS = tuple(product(POLICIES, EXITS[:2]))


def verified_data():
    lock = read_json(REPORT / "confidence_lock.json")
    if lock["settings"] != SETTINGS or any(sha256(REPORT / f) != h for f, h in lock["files"].items()):
        raise ValueError("Confidence snapshot changed")
    cache, info = load_cache()
    frame, _, _ = metadata()
    records = read_json(REPORT / "traces.json")
    if records["cache_sha256"] != info["cache_sha256"] or [
            r["seed"] for r in records["seeds"]] != config()["seeds"]:
        raise ValueError("Wrong cache or seeds")
    for record in records["seeds"]:
        seed = record["seed"]
        ids = partitions(frame, info, seed)
        heads, _ = checked_heads(seed, cache, info, frame, ids)
        trace = build_trace(heads, cache, frame, ids)
        saved = pd.read_csv(REPORT / f"validation_{seed}.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(trace.reset_index(drop=True), saved, check_exact=True)
        fit = trace[trace.partition == "gate_fit"].reset_index(drop=True)
        tune = selection_data(record)
        if sorted(fit.image_id) != ids["gate_fit"] or set(fit.image_id) & set(tune.image_id):
            raise ValueError("Incorrect gate partition")
        yield seed, cache, fit, tune


def local_features(data, cache, name):
    pooled = cache[name][data.feature_row.to_list()]
    z = torch.tensor(data[name + "_logit"].to_numpy(), dtype=pooled.dtype)
    prev = torch.tensor(data.early_logit.to_numpy(), dtype=pooled.dtype) if name == "middle" else None
    return pooled, z, prev


def fit_model(x, y, c, middle):
    scaler = StandardScaler().fit(x)
    if middle:
        scaler.mean_[-1], scaler.scale_[-1] = 0., 1.
    model = LogisticRegression(C=c, max_iter=2000, tol=1e-8).fit(scaler.transform(x), y)
    if model.n_iter_.max() >= model.max_iter:
        raise RuntimeError("Logistic regression failed to converge")
    return scaler, model


def train_one(policy, name, seed, x, y):
    labels, counts = np.unique(y, return_counts=True)
    if labels.tolist() != ([0, 1] if policy == "correctness" else [-1, 0, 1]) or counts.min() < 3:
        raise ValueError("Need all target classes in three folds")
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y))
    losses = []
    for c in CS:
        oof = np.empty((len(y), len(labels)))
        for train, valid in folds:
            scaler, model = fit_model(x[train], y[train], c, name == "middle")
            oof[valid] = model.predict_proba(scaler.transform(x[valid]))
        losses.append(dict(C=c, log_loss=log_loss(y, oof, labels=labels)))
    best = min(losses, key=lambda r: (r["log_loss"], r["C"]))
    scaler, model = fit_model(x, y, best["C"], name == "middle")
    weight = model.coef_ / scaler.scale_
    bias = model.intercept_ - weight @ scaler.mean_
    state = dict(seed=seed, policy=policy, exit=name, classes=labels.tolist(), counts=counts.tolist(),
                 cv=losses, C=best["C"], weight=weight.tolist(), bias=bias.tolist())
    prob = Gate(state).probabilities(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(prob, model.predict_proba(scaler.transform(x))[:, -prob.shape[1]:],
                               atol=1e-12, rtol=1e-12)
    return state


def train(seed, cache, fit):
    if len(fit) != 599 or not fit.partition.eq("gate_fit").all():
        raise ValueError("Only gate_fit rows are permitted")
    matrices = {name: inputs(*local_features(fit, cache, name)).numpy() for name in EXITS[:2]}
    with warnings.catch_warnings(), threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=len(JOBS)) as pool:
        # sklearn 1.6 passes a removed SciPy verbosity switch. Keep convergence warnings.
        warnings.filterwarnings("ignore", "^Unknown solver options: iprint$", OptimizeWarning)
        futures = []
        for policy, name in JOBS:
            y = targets(policy, fit[name + "_correct"].to_numpy(), fit.final_correct.to_numpy())
            futures.append(pool.submit(train_one, policy, name, seed, matrices[name], y))
        return [future.result() for future in futures]


def main():
    deterministic()
    for seed, cache, fit, _ in verified_data():
        states = train(seed, cache, fit)
        save_json(DEST / f"seed_{seed}.json", dict(
            seed=seed, manifest_sha256=sha256(ROOT / f"manifests/seed_{seed}.json"),
            traces_sha256=sha256(REPORT / "traces.json"), gates=states))
        for state in states:
            print(seed, state["policy"], state["exit"], state["counts"], state["C"], flush=True)


if __name__ == "__main__":
    main()
