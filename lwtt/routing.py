"""Confidence replay and conditional inference. Neither interface accepts evaluation labels."""
import numpy as np
import torch

from .models import confidence


def replay(scores, early, middle):
    """Exit indices for an N x 2 array, with equality exiting at the current head."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected two finite scores per bird")
    return np.where(scores[:, 0] >= early, 0, np.where(scores[:, 1] >= middle, 1, 2))


@torch.inference_mode()
def conditional(encoder, heads, images, early, middle):
    """Run later stages only on surviving examples and scatter outputs to input order."""
    b = encoder.backbone
    live = torch.arange(len(images), device=images.device)
    exits = torch.empty_like(live)
    logits = images.new_empty(len(images))
    x = b.maxpool(b.relu(b.bn1(b.conv1(images))))
    x = b.layer1(x)
    for i, (stage, head, threshold) in enumerate(zip(
            (b.layer2, b.layer3, b.layer4), heads.heads, (early, middle, None), strict=True)):
        x = stage(x)
        z = head(b.avgpool(x).flatten(1)).flatten()
        if threshold is None:
            exits[live], logits[live] = i, z
            break
        stop = confidence(z).double() >= threshold
        exits[live[stop]], logits[live[stop]] = i, z[stop]
        live = live[~stop]
        if not len(live):
            break
        x = x[~stop]
    return exits, logits
