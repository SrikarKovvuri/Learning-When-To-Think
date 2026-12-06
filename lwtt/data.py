"""Official metadata validation, image auditing, and persisted split boundaries."""
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from .common import ROOT, config, save_json, sha256

EXPECTED_SPLITS = {0: 4795, 1: 1199, 2: 5794}


def metadata():
    candidates = list((ROOT / "data/raw").rglob("metadata.csv"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one metadata.csv; found {len(candidates)}")
    csv = candidates[0]
    frame = pd.read_csv(csv)
    required = {"img_filename", "y", "place", "split"}
    if not required.issubset(frame.columns):
        raise ValueError("Missing official metadata fields")
    frame["image_id"] = frame["img_filename"].str.replace("\\", "/", regex=False)
    if frame["image_id"].isna().any() or not frame["image_id"].is_unique:
        raise ValueError("Image IDs must be nonempty and unique")
    for col, allowed in (("y", {0, 1}), ("place", {0, 1}), ("split", {0, 1, 2})):
        if not set(frame[col]).issubset(allowed):
            raise ValueError(f"Invalid {col}")
    if frame.groupby("split").size().to_dict() != EXPECTED_SPLITS:
        raise ValueError("Official split sizes differ")
    frame["group"] = 2 * frame["y"] + frame["place"]
    base = csv.parent.resolve()
    for filename in frame["image_id"]:
        path = (base / filename).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise ValueError(f"Missing or unsafe image path: {filename}")
    return frame, base, csv


def make_manifest(frame, seed, metadata_hash):
    cfg = config()
    train = frame[frame.split == 0]
    val = frame[frame.split == 1]
    fit, tune = train_test_split(
        train.image_id.to_numpy(), test_size=cfg["head_tune_fraction"],
        random_state=seed, stratify=train.group.to_numpy(),
    )
    gate, threshold = train_test_split(
        val.image_id.to_numpy(), train_size=cfg["gate_fit_size"],
        test_size=cfg["threshold_select_size"], random_state=seed, stratify=val.group.to_numpy(),
    )
    result = {
        "seed": seed, "metadata_sha256": metadata_hash,
        "head_fit": sorted(fit.tolist()), "head_tune": sorted(tune.tolist()),
        "head_train": sorted(train.image_id.tolist()),
        "gate_fit": sorted(gate.tolist()), "threshold_select": sorted(threshold.tolist()),
        "test": sorted(frame.loc[frame.split == 2, "image_id"].tolist()),
    }
    validate_manifest(result, frame)
    return result


def validate_manifest(manifest, frame):
    names = ["head_fit", "head_tune", "gate_fit", "threshold_select", "test"]
    sets = {name: set(manifest[name]) for name in names}
    for i, left in enumerate(names):
        if len(sets[left]) != len(manifest[left]):
            raise ValueError(f"Repeated IDs in {left}")
        for right in names[i + 1:]:
            if sets[left] & sets[right]:
                raise ValueError(f"Overlapping partitions: {left}, {right}")
    if sets["head_fit"] | sets["head_tune"] != set(frame.loc[frame.split == 0, "image_id"]):
        raise ValueError("Training partition mismatch")
    if set(manifest["head_train"]) != sets["head_fit"] | sets["head_tune"]:
        raise ValueError("Full refit partition mismatch")
    if sets["gate_fit"] | sets["threshold_select"] != set(frame.loc[frame.split == 1, "image_id"]):
        raise ValueError("Validation partition mismatch")
    if sets["test"] != set(frame.loc[frame.split == 2, "image_id"]):
        raise ValueError("Test partition mismatch")
    if len(sets["gate_fit"]) != 599 or len(sets["threshold_select"]) != 600:
        raise ValueError("Gate/threshold partition size mismatch")


def main():
    frame, base, csv = metadata()
    hashes = defaultdict(list)
    rows = []
    for i, row in enumerate(frame.itertuples(index=False)):
        path = base / row.image_id
        with Image.open(path) as picture:
            picture.verify()
        digest = sha256(path)
        hashes[digest].append((row.image_id, int(row.split)))
        rows.append({"image_id": row.image_id, "split": row.split, "sha256": digest})
        if (i + 1) % 2000 == 0:
            print(f"Verified {i + 1}/{len(frame)} images", flush=True)
    duplicates = [items for items in hashes.values() if len(items) > 1]
    cross_split = [items for items in duplicates if len({split for _, split in items}) > 1]
    if cross_split:
        raise ValueError(f"Exact image duplicates cross official splits: {cross_split[:3]}")
    (ROOT / "reports").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "reports/image_checksums.csv", index=False, lineterminator="\n")
    digest = sha256(csv)
    groups = [
        {"split": int(split), "bird": int(y), "background": int(place), "n": int(n)}
        for (split, y, place), n in frame.groupby(["split", "y", "place"]).size().items()
    ]
    save_json(ROOT / "reports/data_audit.json", {
        "metadata_sha256": digest, "n_images": len(frame),
        "split_counts": {str(k): v for k, v in EXPECTED_SPLITS.items()},
        "groups": groups, "exact_duplicate_sets": duplicates,
        "cross_official_split_duplicates": 0,
        "all_images_verified": True,
        "test_performance_evaluated": False,
    })
    for seed in config()["seeds"]:
        save_json(ROOT / f"manifests/seed_{seed}.json", make_manifest(frame, seed, digest))
    print("Data audit and all five split manifests saved", flush=True)


if __name__ == "__main__":
    main()
