"""Per-exit early stopping and fresh full-training refits, preserving the shared run."""
import argparse
import copy
import time

import pandas as pd
import torch

from .common import ROOT, config, read_json, save_json, sha256
from .data import make_manifest, metadata
from .extract import load_cache
from .models import EXITS, BirdHeads, deterministic
from .train_heads import epoch, evaluate, make_training, subset

DEST = ROOT / "artifacts/independent"
SETTINGS = read_json(ROOT / "configs/confidence.json")


def partitions(frame, info, seed):
    path = ROOT / f"manifests/seed_{seed}.json"
    manifest = read_json(path)
    if manifest != make_manifest(frame, seed, info["metadata_sha256"]):
        raise ValueError("Saved partitions differ from the original stratified splits")
    return manifest


def run_epochs(seed, cfg, train, *, holdout=None, durations=None):
    """Frozen heads receive no AdamW updates. Keep the original 1/3 gradient scale."""
    if (holdout is None) == (durations is None):
        raise ValueError("Choose selection or refit")
    model, opt, rng = make_training(seed, cfg)
    history, best, stopped = [], {}, {}
    limit = cfg["max_epochs"] if holdout else max(durations.values())
    for step in range(1, limit + 1):
        online = epoch(model, opt, *train[:2], cfg["head_batch_size"], rng)
        metrics = evaluate(model, *holdout) if holdout else None
        row = {"epoch": step, "online_mean_bce": online}
        for name, head in zip(EXITS, model.heads, strict=True):
            row[name + "_updated"] = name not in stopped
            if name in stopped:
                continue
            if holdout:
                value = metrics[name]["bce"]
                row[name + "_bce"] = value
                row[name + "_accuracy"] = metrics[name]["accuracy"]
                if name not in best or value < best[name][0]:
                    best[name] = (value, step, copy.deepcopy(head.state_dict()))
                done = step - best[name][1] >= cfg["patience"]
            else:
                done = step == durations[name]
            if done or step == limit:
                stopped[name] = step
                head.requires_grad_(False)
        history.append(row)
        if len(stopped) == len(EXITS):
            break
    if holdout:
        durations = {name: best[name][1] for name in EXITS}
        for name, head in zip(EXITS, model.heads, strict=True):
            head.load_state_dict(best[name][2])
    return model.eval(), durations, stopped, pd.DataFrame(history)


def train_one(seed, cache, info, frame):
    start = time.perf_counter()
    out = DEST / f"seed_{seed}"
    if (out / "summary.json").exists():
        raise FileExistsError(f"Completed seed already exists in {out}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = {**config(), **{k: SETTINGS[k] for k in ("max_epochs", "patience")}}
    ids = partitions(frame, info, seed)
    fit, tune, full = [subset(cache, frame, ids[key]) for key in ("head_fit", "head_tune", "head_train")]
    selected, durations, stopped, history = run_epochs(seed, cfg, fit, holdout=tune)
    history.to_csv(out / "selection.csv", index=False, lineterminator="\n")
    print(f"Seed {seed} selected {durations} (stopped at {stopped})", flush=True)
    refit, _, actual, progress = run_epochs(seed, cfg, full, durations=durations)
    if actual != durations:
        raise AssertionError("Refit duration mismatch")
    progress.to_csv(out / "refit.csv", index=False, lineterminator="\n")
    provenance = dict(seed=seed, epochs=durations, config=cfg, cache_sha256=info["cache_sha256"],
                      manifest_sha256=sha256(ROOT / f"manifests/seed_{seed}.json"),
                      backbone_sha256=info["backbone_sha256"],
                      source_sha256={p: sha256(ROOT / "lwtt" / p) for p in
                                     ("independent.py", "models.py", "train_heads.py", "data.py")})
    summary = dict(**provenance, stopped=stopped, fit_n=len(fit[1]), holdout_n=len(tune[1]), refit_n=len(full[1]))
    for phase, model, sample, filename in [
        ("selection", selected, tune, "selection.pt"), ("refit", refit, full, "heads.pt")
    ]:
        path = out / filename
        torch.save(dict(**provenance, phase=phase, state_dict=model.state_dict()), path)
        restored = BirdHeads().eval().requires_grad_(False)
        restored.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
        torch.testing.assert_close(restored(sample[0]), model(sample[0]), rtol=0, atol=0)
        summary[phase] = evaluate(restored, *sample)
        summary[phase + "_sha256"] = sha256(path)
    summary["seconds"] = time.perf_counter() - start
    save_json(out / "summary.json", summary)
    print(f"Seed {seed} full refit verified in {summary['seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, choices=config()["seeds"], default=config()["seeds"])
    args = parser.parse_args()
    deterministic()
    cache, info = load_cache()
    frame, _, _ = metadata()
    for seed in args.seeds:
        train_one(seed, cache, info, frame)


if __name__ == "__main__":
    main()
