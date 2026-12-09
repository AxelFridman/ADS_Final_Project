"""Grad-CAM of the frozen ResNet-18 + logistic model, and where in the image its evidence sits.

The head is linear on globally averaged layer-4 maps after standardisation, so the gradient of
the logit with respect to map k is the constant w_k / (σ_k · H · W). Grad-CAM is then
ReLU(Σ_k w_k / σ_k · A_k), computed here directly, up to a positive factor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional

from spindlebench.vision import nets
from spindlebench.vision.render import candidate_columns


def feature_maps(backbone: nn.Module) -> nn.Module:
    """The backbone without global pooling and head: input image to layer-4 maps."""
    return nn.Sequential(*list(backbone.children())[:-2]).eval()


def head_weights(model) -> np.ndarray:
    """Per-feature weight of the logit on raw (unstandardised) embedding features."""
    return model[-1].coef_.ravel() / model[-2].scale_


@torch.no_grad()
def gradcam(images: np.ndarray, backbone: nn.Module, model, batch_size: int = 32) -> np.ndarray:
    """Maps in [0, 1] at image resolution, one per image; zero where no evidence for a spindle."""
    maps = feature_maps(backbone)
    weights = torch.from_numpy(head_weights(model).astype(np.float32))
    size = images.shape[-1]
    out = []
    for i in range(0, len(images), batch_size):
        activation = maps(nets.imagenet_batch(images[i : i + batch_size]))
        cam = functional.relu(torch.einsum("nkhw,k->nhw", activation, weights))[:, None]
        cam = functional.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)
        peak = cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-12)
        out.append((cam / peak)[:, 0].numpy())
    return np.concatenate(out) if out else np.zeros((0, size, size), dtype=np.float32)


def evidence_regions(cams: np.ndarray, windows: np.ndarray) -> pd.DataFrame:
    """Share of each map's mass in the broad (top) panel and inside the candidate's columns."""
    rows = []
    for cam, window in zip(cams, windows, strict=True):
        size = cam.shape[-1]
        total = max(float(cam.sum()), 1e-12)
        inside = candidate_columns(window[2], size)
        rows.append(
            {
                "broad_panel": float(cam[: size // 2].sum()) / total,
                "candidate_columns": float(cam[:, inside].sum()) / total,
                "candidate_width": float(inside.mean()),
            }
        )
    return pd.DataFrame(rows)
