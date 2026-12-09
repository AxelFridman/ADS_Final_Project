"""Networks that judge candidate windows: ResNet-18 embeddings and small CNNs trained on CPU.

Every estimator takes windows flattened to (n, 3 * n_samples), so scikit-learn's cloning and
the repo's out-of-fold helpers work on them unchanged.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from spindlebench.vision.render import BROAD_SPAN, SIGMA_SPAN, Display, render_many

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SMALL_DISPLAY = Display(size=112, thickness=1)
SHIFT = 25
GAIN_RANGE = (0.9, 1.1)


def unflatten(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x.reshape(len(x), 3, -1)


def scaled_signal(windows: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """1D network input: traces in units of their display span, clipped like ink at the edge."""
    out = windows.astype(np.float32, copy=True)
    out[:, 0] = np.clip(out[:, 0] * gain / BROAD_SPAN, -1.0, 1.0)
    out[:, 1] = np.clip(out[:, 1] * gain / SIGMA_SPAN, -1.0, 1.0)
    return out


def resnet_backbone(pretrained: bool = True, seed: int = 0) -> nn.Module:
    """ResNet-18 up to global average pooling (512 features), ImageNet weights or random."""
    torch.manual_seed(seed)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Identity()
    return model.eval()


def imagenet_batch(images: np.ndarray) -> torch.Tensor:
    """Grey images (n, H, W) repeated over RGB, or colour images (n, 3, H, W), normalised."""
    x = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32))
    if x.ndim == 3:
        x = x[:, None].expand(-1, 3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def embed(images: np.ndarray, backbone: nn.Module, batch_size: int = 64) -> np.ndarray:
    """Backbone features of images in [0, 1], grey or three-channel, shape (n, 512)."""
    backbone.eval()
    parts = [
        backbone(imagenet_batch(images[i : i + batch_size])).numpy()
        for i in range(0, len(images), batch_size)
    ]
    return np.concatenate(parts) if parts else np.zeros((0, 512), dtype=np.float32)


def conv_stack(dims: int, widths: tuple[int, ...], kernel: int, channels: int) -> nn.Sequential:
    conv = nn.Conv1d if dims == 1 else nn.Conv2d
    norm = nn.BatchNorm1d if dims == 1 else nn.BatchNorm2d
    pool = nn.MaxPool1d if dims == 1 else nn.MaxPool2d
    layers: list[nn.Module] = []
    for width in widths:
        layers += [
            conv(channels, width, kernel, padding=kernel // 2),
            norm(width),
            nn.ReLU(),
            pool(2),
        ]
        channels = width
    return nn.Sequential(*layers)


class SmallCNN(nn.Module):
    """Conv blocks, global average pooling and a linear logit; 1D on traces or 2D on images."""

    def __init__(self, dims: int, widths: tuple[int, ...] = (16, 32, 64, 64)) -> None:
        super().__init__()
        kernel, channels = (7, 3) if dims == 1 else (3, 1)
        self.features = conv_stack(dims, widths, kernel, channels)
        self.pool = nn.AdaptiveAvgPool1d(1) if dims == 1 else nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(widths[-1], 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x))).squeeze(-1)


def augment(windows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random time shift (up to SHIFT samples, zero fill) and gain, applied to whole windows."""
    out = np.zeros_like(windows)
    n_samples = windows.shape[-1]
    shifts = rng.integers(-SHIFT, SHIFT + 1, len(windows))
    gains = rng.uniform(*GAIN_RANGE, len(windows)).astype(np.float32)
    for i, (k, g) in enumerate(zip(shifts, gains, strict=True)):
        src = slice(max(0, -k), n_samples - max(0, k))
        dst = slice(max(0, k), n_samples - max(0, -k))
        out[i, :, dst] = windows[i, :, src]
        out[i, :2] *= g
    return out


class WindowNet(BaseEstimator, ClassifierMixin):
    """A SmallCNN trained from scratch on 1D windows (`kind="signal"`) or their images."""

    def __init__(
        self,
        kind: str = "signal",
        seed: int = 0,
        epochs: int = 40,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        display: Display = SMALL_DISPLAY,
    ) -> None:
        self.kind = kind
        self.seed = seed
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.display = display

    def inputs(self, windows: np.ndarray, display: Display | None = None) -> torch.Tensor:
        if self.kind == "signal":
            gain = (display or self.display).gain
            return torch.from_numpy(scaled_signal(windows, gain))
        if self.kind == "image":
            return torch.from_numpy(render_many(windows, display or self.display))[:, None]
        raise ValueError(f"unknown kind {self.kind!r}; choose 'signal' or 'image'")

    def fit(self, x, y):
        windows = unflatten(x)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net_ = SmallCNN(1 if self.kind == "signal" else 2)
        positives = max(float(y.sum()), 1.0)
        weight = torch.tensor((len(y) - positives) / positives)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
        optimiser = torch.optim.AdamW(
            self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        target = torch.from_numpy(y)
        for _ in range(self.epochs):
            self.net_.train()
            batch_inputs = self.inputs(augment(windows, rng))
            for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // self.batch_size)):
                optimiser.zero_grad()
                loss = loss_fn(self.net_(batch_inputs[idx]), target[idx])
                loss.backward()
                optimiser.step()
        self.net_.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, x, display: Display | None = None) -> np.ndarray:
        windows = unflatten(x)
        self.net_.eval()
        p = torch.sigmoid(self.net_(self.inputs(windows, display))).numpy()
        return np.column_stack([1.0 - p, p])

    def predict(self, x) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)
