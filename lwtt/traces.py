"""Verify independent checkpoints and build validation traces keyed to cached features."""
import numpy as np
import pandas as pd
import torch

from .common import ROOT, config, read_json, save_json, sha256
from .data import metadata
from .extract import load_cache
from .independent import DEST, partitions
from .models import EXITS, BirdHeads, confidence, deterministic, predictions
from .train_heads import evaluate, subset

REPORT = ROOT / "reports/confidence"


def checked_heads(seed, cache, info, frame, ids):
    directory = DEST / f"seed_{seed}"
    summary = read_json(directory / "summary.json")
    selection = pd.read_csv(directory / "selection.csv", float_precision="round_trip")
    refit = pd.read_csv(directory / "refit.csv")
    for name in EXITS:
        values = selection[name + "_bce"].dropna()
        chosen = int(values.idxmin()) + 1
        stop = len(values)
        if chosen != summary["epochs"][name] or stop != summary["stopped"][name]:
            raise ValueError("History disagrees with selected epoch or stopping time")
        if not np.array_equal(refit[name + "_updated"], refit.epoch <= chosen):
            raise ValueError("Refit updates differ from the selected duration")
        cfg = summary["config"]
        best_step = 0
        for i, value in enumerate(values, 1):
            if not best_step or value < values.iloc[best_step - 1]:
                best_step = i
            if i - best_step == cfg["patience"] or i == cfg["max_epochs"]:
                break
        else:
            raise ValueError("Selection ended before patience or epoch limit")
        if i != stop:
            raise ValueError("Training continued past patience")
    for phase, filename, split in (("selection", "selection.pt", "head_tune"),
                                   ("refit", "heads.pt", "head_train")):
        path = directory / filename
        if sha256(path) != summary[phase + "_sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["phase"] != phase or saved["seed"] != seed or saved["epochs"] != summary["epochs"]
                or saved["manifest_sha256"] != sha256(ROOT / f"manifests/seed_{seed}.json")
                or saved["cache_sha256"] != info["cache_sha256"]
                or saved["backbone_sha256"] != info["backbone_sha256"]):
            raise ValueError("Unexpected checkpoint provenance")
        heads = BirdHeads().eval().requires_grad_(False)
        heads.load_state_dict(saved["state_dict"])
        metrics = evaluate(heads, *subset(cache, frame, ids[split]))
        if metrics != summary[phase]:
            raise ValueError("Recomputed metrics disagree")
        if phase == "selection":
            for name in EXITS:
                if metrics[name]["bce"] != selection[name + "_bce"].min():
                    raise ValueError("Selection checkpoint did not restore per-head minimum BCE")
    return heads, summary


@torch.inference_mode()
def build_trace(heads, cache, frame, ids):
    validation = frame.loc[frame.split == 1, ["image_id", "y", "place", "group"]].copy()
    validation["partition"] = np.where(validation.image_id.isin(ids["gate_fit"]), "gate_fit", "threshold_select")
    if set(validation.loc[validation.partition == "threshold_select", "image_id"]) != set(ids["threshold_select"]):
        raise ValueError("Unexpected threshold selection IDs")
    index = {key: i for i, key in enumerate(cache["image_ids"])}
    validation["feature_row"] = validation.image_id.map(index)
    features = tuple(cache[name][validation.feature_row.to_list()] for name in EXITS)
    z = heads(features)
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite logits")
    for i, name in enumerate(EXITS):
        validation[name + "_logit"] = z[:, i].double().numpy()
        validation[name + "_confidence"] = confidence(z[:, i]).double().numpy()
        validation[name + "_prediction"] = predictions(z[:, i]).numpy()
        validation[name + "_correct"] = (validation[name + "_prediction"] == validation.y).astype(int)
    return validation


def main():
    deterministic()
    cache, info = load_cache()
    frame, _, _ = metadata()
    REPORT.mkdir(exist_ok=True, parents=True)
    records = []
    for seed in config()["seeds"]:
        ids = partitions(frame, info, seed)
        heads, summary = checked_heads(seed, cache, info, frame, ids)
        trace = build_trace(heads, cache, frame, ids)
        path = REPORT / f"validation_{seed}.csv"
        trace.to_csv(path, index=False, lineterminator="\n")
        records.append(dict(seed=seed, trace_sha256=sha256(path), heads_sha256=summary["refit_sha256"],
                            partition_counts=trace.partition.value_counts().to_dict(), epochs=summary["epochs"]))
        print(f"Seed {seed}: verified selection, refit and {len(trace)} validation records", flush=True)
    save_json(REPORT / "traces.json", dict(cache_sha256=info["cache_sha256"], seeds=records))


if __name__ == "__main__":
    main()
