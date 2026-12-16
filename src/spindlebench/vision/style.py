"""Names and colours of the vision comparison's models, built on the shared visual system."""

from __future__ import annotations

import re

from spindlebench.viz.style import (
    CATEGORICAL,
    EXPERT_COLORS,
    INK_SECONDARY,
    SEQUENTIAL_BLUE,
    detector_color,
    detector_label,
)

FILTER_LABEL = detector_label("filtered")
MODEL_LABELS = {
    "filter": f"{FILTER_LABEL}, with votes",
    "filter_no_votes": f"{FILTER_LABEL}, no votes",
    "image_pretrained": "Image: pretrained ResNet-18",
    "image_pretrained_votes": "Image + votes",
    "image_random": "Image: random-init ResNet-18",
    "signal_cnn": "1D CNN",
    "image_cnn": "Image: small CNN",
    "human_expert2": "Expert 2",
}
MODEL_COLORS = {
    "filter": detector_color("filtered"),
    "filter_no_votes": detector_color("filtered"),
    "image_pretrained": CATEGORICAL[0],
    "image_pretrained_votes": CATEGORICAL[0],
    "image_random": SEQUENTIAL_BLUE[2],
    "signal_cnn": CATEGORICAL[2],
    "image_cnn": CATEGORICAL[6],
    "human_expert2": EXPERT_COLORS["expert2"],
}


def model_family(name: str) -> str:
    """Model name without its seed: 'signal_cnn_s2' -> 'signal_cnn'."""
    return re.sub(r"_s\d+$", "", name)


def model_color(name: str) -> str:
    return MODEL_COLORS.get(model_family(name), INK_SECONDARY)


def model_label(name: str) -> str:
    family = model_family(name)
    label = MODEL_LABELS.get(family, family)
    return label if family == name else f"{label}, seed {name.rsplit('_s', 1)[1]}"
