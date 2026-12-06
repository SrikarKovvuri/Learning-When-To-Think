"""Train-only epoch selection followed by full-training refits, one run per seed."""
import argparse
import copy
import subprocess

import pandas as pd
import torch
import torch.nn.functional as F

from .common import ROOT, config, read_json, save_json, sha256
from .data import metadata, validate_manifest
from .extract import load_cache
from .models import EXITS, BirdHeads, deterministic, predictions


def loss(logits, labels):
    # Mean across examples and exits = average of the three head BCE losses.
    return F.binary_cross_entropy_with_logits(logits, labels[:, None].expand_as(logits))


def subset(cache, frame, ids):
    lookup = {image_id: i for i, image_id in enumerate(cache["image_ids"])}
    indexed = frame.set_index("image_id").loc[ids]
    if not (indexed.split == 0).all():
        raise ValueError("Head fitting/evaluation accepts official training images only")
    indices = torch.tensor([lookup[image_id] for image_id in ids])
    x = tuple(cache[name][indices] for name in EXITS)
    y = torch.tensor(indexed.y.to_numpy(), dtype=torch.float32)
    groups = torch.tensor(indexed.group.to_numpy(), dtype=torch.int64)
    return x, y, groups


def evaluate(heads, x, y, groups):
    heads.eval()
    with torch.no_grad():
        z = heads(x)
        correct = predictions(z) == y[:, None].long()
        bce = F.binary_cross_entropy_with_logits(z, y[:, None].expand_as(z), reduction="none").mean(0)
    metrics = {"mean_bce": float(bce.mean()), "n": len(y)}
    for k, name in enumerate(EXITS):
        metrics[name] = {
            "bce": float(bce[k]), "accuracy": float(correct[:, k].double().mean()),
            "groups": {
                str(g): {"n": int((groups == g).sum()),
                         "accuracy": float(correct[groups == g, k].double().mean())}
                for g in sorted(groups.unique().tolist())
            },
        }
    return metrics


def epoch(heads, optimizer, x, y, batch_size, generator):
    heads.train()
    permutation = torch.randperm(len(y), generator=generator)
    total = 0.0
    for ids in permutation.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        value = loss(heads(tuple(part[ids] for part in x)), y[ids])
        if not torch.isfinite(value):
            raise FloatingPointError("Nonfinite head loss")
        value.backward()
        optimizer.step()
        total += float(value.detach()) * len(ids)
    return total / len(y)


def make_training(seed, cfg):
    deterministic(seed)
    heads = BirdHeads()
    optimizer = torch.optim.AdamW(heads.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    return heads, optimizer, generator


def train_seed(seed, cache, cache_info, frame):
    cfg = config()
    manifest_path = ROOT / f"manifests/seed_{seed}.json"
    manifest = read_json(manifest_path)
    validate_manifest(manifest, frame)
    if manifest["metadata_sha256"] != cache_info["metadata_sha256"]:
        raise ValueError("Manifest/cache metadata mismatch")
    output = ROOT / f"artifacts/heads/seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists():
        raise FileExistsError(f"Completed seed already exists: {output}; verify it rather than overwriting")
    fit = subset(cache, frame, manifest["head_fit"])
    tune = subset(cache, frame, manifest["head_tune"])
    full = subset(cache, frame, manifest["head_train"])
    heads, optimizer, generator = make_training(seed, cfg)
    initial = evaluate(heads, *tune)
    history, best = [], None
    for number in range(1, cfg["max_epochs"] + 1):
        fit_loss = epoch(heads, optimizer, fit[0], fit[1], cfg["head_batch_size"], generator)
        metrics = evaluate(heads, *tune)
        row = {"epoch": number, "fit_online_bce": fit_loss, "tune_mean_bce": metrics["mean_bce"]}
        for name in EXITS:
            row[f"tune_{name}_bce"] = metrics[name]["bce"]
            row[f"tune_{name}_accuracy"] = metrics[name]["accuracy"]
        history.append(row)
        if best is None or metrics["mean_bce"] < best["metrics"]["mean_bce"]:
            best = {"epoch": number, "metrics": metrics, "state_dict": copy.deepcopy(heads.state_dict())}
        if number % 25 == 0:
            print(f"Seed {seed}: selection epoch {number}, holdout BCE {metrics['mean_bce']:.5f}, best epoch {best['epoch']}", flush=True)
    pd.DataFrame(history).to_csv(output / "selection_history.csv", index=False, lineterminator="\n")
    provenance = {
        "seed": seed, "config": cfg, "config_sha256": sha256(ROOT / "configs/heads.json"),
        "manifest_sha256": sha256(manifest_path), "cache_sha256": cache_info["cache_sha256"],
        "backbone_sha256": cache_info["backbone_sha256"],
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "torch": str(torch.__version__), "training_device": "cpu",
        "source_sha256": {name: sha256(ROOT / "lwtt" / name) for name in
                          ("common.py", "data.py", "extract.py", "models.py", "train_heads.py")},
    }
    torch.save({"state_dict": best["state_dict"], "epoch": best["epoch"], "phase": "internal_selection",
                **provenance}, output / "selection.pt")
    # Reset parameters, optimizer, and RNG; refit on all official training images.
    heads, optimizer, generator = make_training(seed, cfg)
    refit_history = []
    for number in range(1, best["epoch"] + 1):
        fit_loss = epoch(heads, optimizer, full[0], full[1], cfg["head_batch_size"], generator)
        refit_history.append({"epoch": number, "train_online_bce": fit_loss})
    final_metrics = evaluate(heads, *full)
    heads.eval().requires_grad_(False)
    checkpoint = {"state_dict": heads.state_dict(), "epoch": best["epoch"], "phase": "full_train_refit",
                  "exit_names": list(EXITS), "train_image_ids": manifest["head_train"], **provenance}
    torch.save(checkpoint, output / "heads.pt")
    # Verify serialization against exact model outputs.
    restored = BirdHeads()
    restored.load_state_dict(torch.load(output / "heads.pt", weights_only=True)["state_dict"])
    restored.eval().requires_grad_(False)
    with torch.no_grad():
        probe = tuple(x[:32] for x in full[0])
        torch.testing.assert_close(restored(probe), heads(probe), rtol=0, atol=0)
    pd.DataFrame(refit_history).to_csv(output / "refit_history.csv", index=False, lineterminator="\n")
    summary = {
        **provenance, "selected_epoch": best["epoch"],
        "selection_fit_n": len(fit[1]), "selection_holdout_n": len(tune[1]), "refit_n": len(full[1]),
        "initial_internal_holdout": initial, "selected_internal_holdout": best["metrics"],
        "full_training_metrics_not_test": final_metrics,
        "selected_at_max_epoch": best["epoch"] == cfg["max_epochs"],
        "serialization_exact": True, "checkpoint_sha256": sha256(output / "heads.pt"),
        "official_validation_performance_evaluated": False, "test_performance_evaluated": False,
    }
    save_json(output / "summary.json", summary)
    print(f"Seed {seed} COMPLETE: selected epoch {best['epoch']}; full-training refit saved", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=config()["seeds"])
    args = parser.parse_args()
    if not set(args.seeds).issubset(config()["seeds"]):
        raise ValueError("Seed is not in the prespecified configuration")
    cache, info = load_cache()
    frame, _, _ = metadata()
    for seed in args.seeds:
        train_seed(seed, cache, info, frame)


if __name__ == "__main__":
    main()
