"""Run locked Waterbirds policies on real validation images and optionally export a narrated-by-you clip."""
import argparse
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from .common import ROOT, read_json, save_json, sha256
from .costs import ledger
from .extract import Images
from .gates import POLICIES, gate_costs
from .independent import DEST
from .models import EXITS, BirdHeads, FrozenEncoder, confidence, deterministic, state_hash
from .routing import conditional, replay
from .sweep import selection_data
from .sweep_gates import OUT, REPORT, load_gates, locked_files, read

# Two deliberately contrasting examples from the threshold-selection partition.
EXAMPLES = {
    "047.American_Goldfinch/American_Goldfinch_0106_32182.jpg": "American goldfinch",
    "141.Artic_Tern/Artic_Tern_0052_143244.jpg": "Arctic tern",
}
LABELS = ("Landbird", "Waterbird")
OUTPUT = ROOT / "logs/demo"
SEED = 0


def setup(cap, device):
    if locked_files() != read_json(OUT / "lock.json")["files"]:
        raise ValueError("Learned policy artifacts differ from the saved comparison")
    for filename, digest in read_json(REPORT / "confidence_lock.json")["files"].items():
        if sha256(REPORT / filename) != digest:
            raise ValueError(f"Confidence artifact changed: {filename}")
    record = next(r for r in read_json(REPORT / "traces.json")["seeds"] if r["seed"] == SEED)
    data = selection_data(record).set_index("image_id").loc[list(EXAMPLES)].reset_index()
    # Limit file access to the selected records. Do not scan the whole dataset during a demo.
    csv, = (ROOT / "data/raw").rglob("metadata.csv")
    hashes = read("image_checksums", ROOT / "reports").set_index("image_id")
    for path in data.image_id:
        if sha256(csv.parent / path) != hashes.loc[path, "sha256"]:
            raise ValueError("Raw input differs from the original data audit")
    checkpoint = torch.load(DEST / f"seed_{SEED}/heads.pt", weights_only=True, map_location="cpu")
    encoder = FrozenEncoder()
    if state_hash(encoder) != checkpoint["backbone_sha256"]:
        raise ValueError("Unexpected backbone")
    heads = BirdHeads().eval().requires_grad_(False)
    heads.load_state_dict(checkpoint["state_dict"])
    policies = {}
    scores = read("scores")
    for name in ("confidence", *POLICIES):
        learned = name != "confidence"
        folder = OUT if learned else REPORT
        rows = read("caps", folder).merge(read("selected", folder), validate="m:1")
        rows = rows[(rows.seed == SEED) & ((rows.cap * 100).round() == cap)]
        if learned:
            rows = rows[rows.policy == name]
        row, = rows.itertuples()
        if learned:
            thresholds = (row.live_early, row.live_middle)
            gates = [g.to(device) for g in load_gates(SEED, name)]
            cost = gate_costs(name)["routed"]
            saved = scores[(scores.policy == name) & (scores.seed == SEED)]
            expected = saved.set_index("image_id").loc[data.image_id, ["early", "middle"]].to_numpy()
        else:
            thresholds = (row.early, row.middle)
            gates = None
            cost = ledger()["confidence"]
            expected = data[["early_confidence", "middle_confidence"]].to_numpy()
        policies[name] = (thresholds, gates, cost, replay(expected, *thresholds))
    return encoder.to(device), heads.to(device), data, Images(data, csv.parent), policies


def run_route(encoder, heads, x, thresholds, gates, cost):
    """Capture only heads and gates that actually run for this one input."""
    logits, scores = [], []
    hooks = []
    try:
        for head in heads.heads:
            hooks.append(head.register_forward_hook(lambda m, args, out: logits.append(out.item())))
        for gate in gates or []:
            hooks.append(gate.register_forward_hook(lambda m, args, out: scores.append(out.item())))
        route, answer = conditional(encoder, heads, x.unsqueeze(0), *thresholds, gates)
    finally:
        for hook in hooks:
            hook.remove()
    if route.item() + 1 != len(logits) or answer.item() != logits[-1]:
        raise AssertionError("Unexpected conditional path")
    stages = []
    for i, z in enumerate(logits):
        step = dict(exit=EXITS[i], prediction=LABELS[int(z >= 0)], confidence=confidence(torch.tensor(z)).item())
        if i < 2:
            score = scores[i] if gates else step["confidence"]
            if (score >= thresholds[i]) != (route.item() == i):
                raise AssertionError("Recorded score does not explain the exit")
            step.update(score=score, threshold=thresholds[i])
        stages.append(step)
    return dict(stages=stages, prediction=stages[-1]["prediction"], operations=cost[stages[-1]["exit"]],
                compute=cost[stages[-1]["exit"]] / ledger()["reference"])


@torch.inference_mode()
def run(cap=75, device="cpu"):
    deterministic()
    print(f"Waterbirds validation | ResNet-18 | seed {SEED} | {cap}% mean compute cap | {device}", flush=True)
    encoder, heads, data, images, policies = setup(cap, device)
    results, inputs = [], []
    for i, bird in enumerate(data.itertuples()):
        x = images[i].to(device)
        print(f"\nInput {i + 1}: {bird.image_id} -> {tuple(x.shape)}")
        routes = {}
        for name, (thresholds, gates, cost, expected) in policies.items():
            result = run_route(encoder, heads, x, thresholds, gates, cost)
            idx = expected[i]
            if (result["stages"][-1]["exit"] != EXITS[idx]
                    or result["prediction"] != LABELS[getattr(bird, EXITS[idx] + "_prediction")]):
                raise AssertionError("Live prediction differs from validation replay")
            routes[name] = result
            print(f"  {name.capitalize():<12}  {EXITS[idx]:<7}  {result['prediction']:<10}  "
                  f"{result['compute']:.2%} of full compute", flush=True)
        # Labels and background enter only after inference, for presentation.
        results.append(dict(image=bird.image_id, species=EXAMPLES[bird.image_id], truth=LABELS[bird.y],
                            background=("land", "water")[bird.place], routes=routes))
        print(f"  Ground truth: {LABELS[bird.y]}  |  all exits and predictions verified")
        inputs.append(x.cpu())
    return dict(seed=SEED, cap=cap, device=device, examples=results), inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cap", type=int, choices=range(55, 101, 5), default=75)
    parser.add_argument("--video", action="store_true", help="Export a silent clip under logs/demo using FFmpeg")
    args = parser.parse_args()
    result, images = run(args.cap, args.device)
    output = OUTPUT / f"validation-{args.cap}.json"
    save_json(output, result)
    print(output)
    if args.video:
        from .demo_video import render
        render(result, images, output.with_suffix(".mp4"))


if __name__ == "__main__":
    main()
