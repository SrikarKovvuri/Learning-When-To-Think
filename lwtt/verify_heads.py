"""Audit trained checkpoints without evaluating official validation/test performance."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .common import ROOT, config, read_json, save_json, sha256
from .data import make_manifest, metadata, validate_manifest
from .extract import Images, load_cache
from .models import EXITS, BirdHeads, FrozenEncoder, deterministic, state_hash
from .train_heads import evaluate, subset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=config()["seeds"])
    args = parser.parse_args()
    deterministic(0)
    cache, info = load_cache()
    frame, base, csv = metadata()
    encoder = FrozenEncoder().cuda()
    if state_hash(encoder) != info["backbone_sha256"]:
        raise AssertionError("Cached features do not match the specified pretrained backbone")
    # Two actual training images from each group, not official validation/test.
    probes = frame[frame.split == 0].groupby("group", group_keys=False).head(2).copy()
    images = Images(probes, base)
    batch = torch.stack([images[i] for i in range(len(images))]).cuda()
    with torch.no_grad():
        live = tuple(x.cpu() for x in encoder(batch))
    lookup = {image_id: i for i, image_id in enumerate(cache["image_ids"])}
    indices = [lookup[x] for x in probes.image_id]
    cached = tuple(cache[name][indices] for name in EXITS)
    errors = {}
    for name, actual, expected in zip(EXITS, live, cached, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        errors[name] = float((actual - expected).abs().max())
    rows, checked = [], []
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), constrained_layout=True)
    colors = plt.get_cmap("tab10")
    for seed in args.seeds:
        path = ROOT / f"artifacts/heads/seed_{seed}"
        summary = read_json(path / "summary.json")
        manifest_path = ROOT / f"manifests/seed_{seed}.json"
        manifest = read_json(manifest_path)
        validate_manifest(manifest, frame)
        if manifest != make_manifest(frame, seed, sha256(csv)):
            raise AssertionError("Manifest no longer reproduces")
        checkpoint = torch.load(path / "heads.pt", map_location="cpu", weights_only=True)
        if summary["checkpoint_sha256"] != sha256(path / "heads.pt"):
            raise AssertionError("Head checkpoint checksum mismatch")
        for artifact in (summary, checkpoint):
            assert artifact["config_sha256"] == sha256(ROOT / "configs/heads.json")
            assert artifact["manifest_sha256"] == sha256(manifest_path)
            assert artifact["cache_sha256"] == info["cache_sha256"]
            assert artifact["backbone_sha256"] == info["backbone_sha256"]
        for name, digest in checkpoint["source_sha256"].items():
            assert digest == sha256(ROOT / "lwtt" / name), f"Source changed: {name}"
        assert checkpoint["phase"] == "full_train_refit"
        assert checkpoint["train_image_ids"] == manifest["head_train"]
        assert not summary["official_validation_performance_evaluated"]
        assert not summary["test_performance_evaluated"]
        history = pd.read_csv(path / "selection_history.csv")
        refit = pd.read_csv(path / "refit_history.csv")
        assert len(history) == config()["max_epochs"]
        assert np.isfinite(history.to_numpy()).all()
        assert np.isfinite(refit.to_numpy()).all()
        chosen = int(history.loc[history.tune_mean_bce.idxmin(), "epoch"])
        assert chosen == summary["selected_epoch"] == checkpoint["epoch"] == len(refit)
        assert summary["selected_internal_holdout"]["mean_bce"] < summary["initial_internal_holdout"]["mean_bce"]
        heads = BirdHeads().eval().requires_grad_(False)
        heads.load_state_dict(checkpoint["state_dict"])
        assert sum(p.numel() for p in heads.parameters()) == 899
        with torch.no_grad():
            torch.testing.assert_close(heads(live), heads(cached), rtol=1e-4, atol=1e-5)
            assert torch.equal(heads(live) >= 0, heads(cached) >= 0)
        full = subset(cache, frame, manifest["head_train"])
        measured = evaluate(heads, *full)
        assert measured == summary["full_training_metrics_not_test"]
        selection = BirdHeads().eval().requires_grad_(False)
        selection_checkpoint = torch.load(path / "selection.pt", map_location="cpu", weights_only=True)
        selection.load_state_dict(selection_checkpoint["state_dict"])
        assert selection_checkpoint["epoch"] == chosen
        tune = subset(cache, frame, manifest["head_tune"])
        assert evaluate(selection, *tune) == summary["selected_internal_holdout"]
        for i, name in enumerate(EXITS):
            axes[i].plot(history.epoch, history[f"tune_{name}_bce"], color=colors(seed), label=f"Seed {seed}")
            axes[i].scatter([chosen], [history.loc[history.epoch == chosen, f"tune_{name}_bce"].iloc[0]],
                            s=18, color=colors(seed))
            rows.append({
                "seed": seed, "exit": name, "selected_epoch": chosen,
                "internal_holdout_n": summary["selection_holdout_n"],
                "internal_holdout_bce": summary["selected_internal_holdout"][name]["bce"],
                "internal_holdout_accuracy": summary["selected_internal_holdout"][name]["accuracy"],
                "full_train_accuracy": measured[name]["accuracy"],
                "full_train_bce": measured[name]["bce"],
            })
        checked.append({"seed": seed, "selected_epoch": chosen, "checkpoint_sha256": sha256(path / "heads.pt"),
                        "recomputed_metrics_match": True, "live_and_cached_predictions_match": True})
    for ax, name in zip(axes, EXITS, strict=True):
        ax.set_title(f"{name.capitalize()} head")
        ax.set_xlabel("Selection training epoch")
        ax.set_ylabel("Internal holdout BCE (nats)")
        ax.grid(alpha=0.2)
    axes[-1].legend(fontsize=8)
    fig.suptitle("Head development curves — official training holdouts only")
    fig.savefig(ROOT / "reports/head_training_curves.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(ROOT / "reports/head_review.csv", index=False, lineterminator="\n")
    save_json(ROOT / "reports/head_verification.json", {
        "seeds_checked": args.seeds, "checks": checked,
        "cache_matches_pretrained_backbone": True, "live_probe_images": len(probes),
        "feature_max_absolute_errors": errors,
        "test_images_in_cache": 0, "test_performance_evaluated": False,
        "official_validation_performance_evaluated": False,
    })
    print("Verified checkpoints, manifests, recomputed development metrics, and live/cache agreement", flush=True)


if __name__ == "__main__":
    main()
