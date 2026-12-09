"""Grad-CAM of the frozen ResNet-18 + logistic model, and where in the image its evidence sits.

The head is linear on globally averaged layer-4 maps after standardisation, so the gradient of
the logit with respect to map k is the constant w_k / (σ_k · H · W). Grad-CAM is then
ReLU(Σ_k w_k / σ_k · A_k), computed here directly, up to a positive factor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import maximum_filter
from torch import nn
from torch.nn import functional

from spindlebench.vision import nets
from spindlebench.vision.render import INK, candidate_columns

NEAR_INK = 1 / 14


def feature_maps(backbone: nn.Module) -> nn.Module:
    """The backbone without global pooling and head: input image to layer-4 maps."""
    return nn.Sequential(*list(backbone.children())[:-2]).eval()


def head_weights(model) -> np.ndarray:
    """Per-feature weight of the logit on raw (unstandardised) embedding features."""
    return model[-1].coef_.ravel() / model[-2].scale_


@torch.no_grad()
def raw_cams(
    images: np.ndarray, backbone: nn.Module, weights: np.ndarray, batch_size: int = 32
) -> np.ndarray:
    """Unnormalised ReLU(Σ w_k · A_k) maps at the images' resolution."""
    maps = feature_maps(backbone)
    w = torch.from_numpy(np.asarray(weights, dtype=np.float32))
    shape = tuple(images.shape[-2:])
    out = []
    for i in range(0, len(images), batch_size):
        activation = maps(nets.imagenet_batch(images[i : i + batch_size]))
        cam = functional.relu(torch.einsum("nkhw,k->nhw", activation, w))[:, None]
        cam = functional.interpolate(cam, size=shape, mode="bilinear", align_corners=False)
        out.append(cam[:, 0].numpy())
    return np.concatenate(out) if out else np.zeros((0, *shape), dtype=np.float32)


def normalise(cams: np.ndarray) -> np.ndarray:
    peak = cams.reshape(len(cams), -1).max(axis=1) if len(cams) else np.zeros(0)
    return cams / np.maximum(peak, 1e-12)[:, None, None]


def gradcam(images: np.ndarray, backbone: nn.Module, model, batch_size: int = 32) -> np.ndarray:
    """Maps in [0, 1] at image resolution, one per image; zero where no evidence for a spindle."""
    return normalise(raw_cams(images, backbone, head_weights(model), batch_size))


def split_gradcam(images: np.ndarray, backbone: nn.Module, model) -> np.ndarray:
    """Maps for split images (n, 2, h, w): each panel's map from its half of the head's weights,
    stacked broad over sigma and scaled by their joint peak, so they compare with stacked maps."""
    weights = head_weights(model)
    half = len(weights) // 2
    parts = [raw_cams(images[:, k], backbone, weights[k * half : (k + 1) * half]) for k in range(2)]
    return normalise(np.concatenate(parts, axis=1))


def near_ink(image: np.ndarray, radius: int) -> np.ndarray:
    """Pixels within `radius` of a trace, for a grey image or the two trace channels."""
    ink = image == INK if image.ndim == 2 else (image[:2] == INK).any(axis=0)
    return maximum_filter(ink, size=2 * radius + 1)


def evidence_regions(
    cams: np.ndarray, windows: np.ndarray, images: np.ndarray | None = None
) -> pd.DataFrame:
    """Share of each map's mass in the top half, inside the candidate's columns and near ink.

    `near_ink` is the share within NEAR_INK of the image size from a trace (half a layer-4 cell
    at 224 px) and `ink_area` the share of pixels that region covers, its value for a flat map.
    """
    rows = []
    for k, (cam, window) in enumerate(zip(cams, windows, strict=True)):
        size = cam.shape[-1]
        total = max(float(cam.sum()), 1e-12)
        inside = candidate_columns(window[2], size)
        row = {
            "broad_panel": float(cam[: size // 2].sum()) / total,
            "candidate_columns": float(cam[:, inside].sum()) / total,
            "candidate_width": float(inside.mean()),
        }
        if images is not None:
            region = near_ink(images[k], max(round(size * NEAR_INK), 1))
            row["near_ink"] = float(cam[region].sum()) / total
            row["ink_area"] = float(region.mean())
        rows.append(row)
    return pd.DataFrame(rows)
