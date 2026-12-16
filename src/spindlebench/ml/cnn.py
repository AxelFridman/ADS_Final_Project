"""A small 1D convolutional network that judges candidate spindles from the trace itself.

The classifier in `spindlebench.ml.models` reads eighteen numbers per candidate. This one reads
the samples: a window centred on the candidate, as two channels (the recording and its 11-16 Hz
part). It exists to answer whether a network that sees the waveform beats hand-made features on a
dataset this small, and whether augmentation or pre-training on simulated sleep closes the gap.

Needs the optional `dl` extra (`pip install -e ".[dl]"`); importing torch is deferred so the rest
of the package works without it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from spindlebench.dsp import bandpass
from spindlebench.features import SIGMA_BAND, centred_windows
from spindlebench.ml.models import best_threshold
from spindlebench.recording import Recording

WINDOW = 2.0
SCALE = 50.0
EPOCHS = 60
BATCH = 64
LEARNING_RATE = 1e-3


def require_torch():
    """The torch module, or a clear error naming the extra that provides it."""
    try:
        import torch
    except ModuleNotFoundError as error:  # pragma: no cover - depends on the environment
        raise ModuleNotFoundError(
            "the 1D CNN needs PyTorch; install the optional extra with: pip install -e '.[dl]'"
        ) from error
    return torch


def candidate_windows(
    candidates: pd.DataFrame, recording: Recording, window: float = WINDOW
) -> np.ndarray:
    """(n, 2, samples) windows centred on each candidate: the signal and its sigma band."""
    signal = np.asarray(recording.signal, dtype=float)
    sigma = bandpass(signal, recording.sf, *SIGMA_BAND)
    raw = centred_windows(candidates, signal, recording.sf, window)
    band = centred_windows(candidates, sigma, recording.sf, window)
    if raw.shape[0] == 0:
        return np.empty((0, 2, max(2, round(window * recording.sf))))
    return np.stack([raw, band], axis=1) / SCALE


def stack_windows(
    frame: pd.DataFrame, recordings: Sequence[Recording], window: float = WINDOW
) -> np.ndarray:
    """Windows for a candidate table spanning several recordings, in the table's row order."""
    by_id = {rec.id: rec for rec in recordings}
    pieces = {}
    for name, part in frame.groupby("recording", sort=False):
        pieces[name] = candidate_windows(part, by_id[name], window)
    widths = {piece.shape[-1] for piece in pieces.values() if piece.shape[0]}
    if len(widths) > 1:
        raise ValueError(f"recordings disagree on window length: {sorted(widths)}")
    order = frame["recording"].to_numpy()
    counts = dict.fromkeys(pieces, 0)
    rows = []
    for name in order:
        rows.append(pieces[name][counts[name]])
        counts[name] += 1
    return np.stack(rows) if rows else np.empty((0, 2, 0))


def make_net(samples: int, seed: int = 0):
    """Three strided convolutions, global average pooling and one logit per window."""
    torch = require_torch()
    from torch import nn

    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Conv1d(2, 16, 7, stride=2, padding=3),
        nn.BatchNorm1d(16),
        nn.ReLU(),
        nn.Conv1d(16, 32, 5, stride=2, padding=2),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Conv1d(32, 64, 3, stride=2, padding=1),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(64, 1),
    )


def augment(batch, generator):
    """Random gain, shift and polarity: the changes a scorer would call the same spindle."""
    torch = require_torch()
    gain = torch.empty(batch.shape[0], 1, 1).uniform_(0.8, 1.25, generator=generator)
    flip = torch.where(torch.rand(batch.shape[0], 1, 1, generator=generator) < 0.5, -1.0, 1.0)
    shifted = torch.roll(
        batch, int(torch.randint(-20, 21, (1,), generator=generator).item()), dims=-1
    )
    noise = 0.02 * torch.randn(batch.shape, generator=generator)
    return shifted * gain * flip + noise


@dataclass
class CNNResult:
    """Out-of-fold probability per candidate and the threshold chosen without seeing it."""

    probability: np.ndarray
    threshold: float


def _loader(windows, labels, batch: int, seed: int):
    torch = require_torch()
    from torch.utils.data import DataLoader, TensorDataset

    dataset = TensorDataset(
        torch.tensor(windows, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch, shuffle=True, generator=generator)


def fit(
    windows: np.ndarray,
    labels: np.ndarray,
    epochs: int = EPOCHS,
    augmentation: bool = False,
    seed: int = 0,
    net=None,
):
    """Train (or keep training) the network on windows with 0/1 labels."""
    torch = require_torch()
    from torch import nn

    net = make_net(windows.shape[-1], seed) if net is None else net
    positives = max(float(labels.sum()), 1.0)
    weight = torch.tensor([(len(labels) - positives) / positives], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimiser = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(seed + 1)
    net.train()
    for _ in range(epochs):
        for batch, target in _loader(windows, labels, BATCH, seed):
            batch = augment(batch, generator) if augmentation else batch
            optimiser.zero_grad()
            loss = criterion(net(batch).squeeze(-1), target)
            loss.backward()
            optimiser.step()
    return net


def predict(net, windows: np.ndarray) -> np.ndarray:
    torch = require_torch()

    net.eval()
    with torch.no_grad():
        logits = net(torch.tensor(windows, dtype=torch.float32)).squeeze(-1)
        return torch.sigmoid(logits).numpy()


def cross_validate(
    frame: pd.DataFrame,
    windows: np.ndarray,
    missed: dict[str, int] | None = None,
    epochs: int = EPOCHS,
    augmentation: bool = False,
    pretrain: tuple[np.ndarray, np.ndarray] | None = None,
    seed: int = 0,
) -> CNNResult:
    """Leave-one-recording-out probabilities; the threshold comes from the training recordings."""
    labels = frame["label"].to_numpy(dtype=float)
    groups = frame["recording"].to_numpy()
    missed = dict(missed or {})
    probability = np.full(len(frame), np.nan)
    thresholds = []
    for held_out in pd.unique(groups):
        test = groups == held_out
        train = ~test
        start = None
        if pretrain is not None:
            start = fit(*pretrain, epochs=max(1, epochs // 2), augmentation=augmentation, seed=seed)
        net = fit(
            windows[train], labels[train], epochs, augmentation=augmentation, seed=seed, net=start
        )
        probability[test] = predict(net, windows[test])
        inner = predict(net, windows[train])
        n_missed = sum(missed.get(g, 0) for g in pd.unique(groups[train]))
        thresholds.append(best_threshold(inner, labels[train], n_missed))
    return CNNResult(probability=probability, threshold=float(np.median(thresholds)))


def pooled_scores(
    probability: np.ndarray, labels: np.ndarray, threshold: float, n_gold: int
) -> dict[str, float]:
    """Precision, recall and F1 over every recording, counting unproposed gold events as misses."""
    keep = probability >= threshold
    tp = int(np.sum(keep & (labels == 1)))
    fp = int(np.sum(keep & (labels == 0)))
    fn = n_gold - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
