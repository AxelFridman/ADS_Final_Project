"""DREAMS: every candidate classifier of the vision comparison, cached under results/vision.

Needs `spindlebench run dreams` first, whose candidate table and missed counts it reuses, so
every model judges exactly the candidates the feature filter judged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from spindlebench.datasets import dreams
from spindlebench.detectors import PRIMARY
from spindlebench.evaluation import gold_standards
from spindlebench.evaluation.gold import EvaluationTarget
from spindlebench.ml import feature_columns, make_model, vote_column
from spindlebench.pipeline.expert import filter_features, load_expert_results
from spindlebench.pipeline.store import (
    read_object,
    read_table,
    results_path,
    write_object,
    write_table,
)
from spindlebench.recording import Recording
from spindlebench.vision import nets
from spindlebench.vision.compare import compare
from spindlebench.vision.display import display_sweep, flip_summary
from spindlebench.vision.experiment import (
    cross_validate_estimator,
    expert_targets,
    flat,
    human_scores,
    leaderboard,
    recording_windows,
    score_predictions,
)
from spindlebench.vision.gradcam import evidence_regions, gradcam, split_gradcam
from spindlebench.vision.render import SIZE, Display, render_many
from spindlebench.vision.windows import WINDOW

SEEDS = (0, 1, 2)
HIGH_RESOLUTION = 448
CROP = 3.0
TIGHT = Display(broad_span=60.0, sigma_span=20.0)
VARIANTS = {
    "channels": (Display(layout="channels"), WINDOW),
    "crop": (Display(), CROP),
    "channels_crop": (Display(layout="channels"), CROP),
    "tight": (TIGHT, WINDOW),
    "split": (replace(TIGHT, layout="split"), WINDOW),
    "channels_tight": (replace(TIGHT, layout="channels"), WINDOW),
    "split_unshaded": (replace(TIGHT, layout="split", shade=False), WINDOW),
}
VOTES = [*(vote_column(name) for name in PRIMARY), "n_votes"]


@dataclass
class VisionInputs:
    recordings: list[Recording]
    candidates: pd.DataFrame
    missed: dict[str, int]
    windows: np.ndarray
    union: dict[str, EvaluationTarget]
    expert1: dict[str, EvaluationTarget]


def vision_dir(*parts: str) -> Path:
    return results_path("vision", *parts)


def load_inputs() -> VisionInputs:
    recordings = dreams.load_all()
    saved = load_expert_results(["candidates", "missed"])
    candidates = saved["candidates"].reset_index(drop=True)
    missed = dict(zip(saved["missed"]["recording"], saved["missed"]["missed"], strict=True))
    union = gold_standards(recordings, "union")
    return VisionInputs(
        recordings=recordings,
        candidates=candidates,
        missed=missed,
        windows=recording_windows(recordings, candidates),
        union=union,
        expert1=expert_targets(recordings, union),
    )


def embedding(
    windows: np.ndarray, pretrained: bool, seed: int = 0, display: Display | None = None
) -> pd.DataFrame:
    """ResNet-18 features of the rendered windows, as columns emb_0 … emb_511.

    In the split layout each trace's panel is embedded on its own and the two feature vectors are
    concatenated (broad first), giving emb_0 … emb_1023.
    """
    display = display or Display()
    images = render_many(windows, display)
    backbone = nets.resnet_backbone(pretrained, seed)
    if display.layout == "split":
        values = np.hstack([nets.embed(images[:, k], backbone) for k in range(2)])
    else:
        values = nets.embed(images, backbone)
    return pd.DataFrame(values, columns=[f"emb_{i}" for i in range(values.shape[1])])


def variant_view(inputs: VisionInputs, variant: str | None) -> tuple[np.ndarray, Display]:
    """Windows and display of a rendering variant; None is the primary 5 s stacked view."""
    if variant is None:
        return inputs.windows, Display()
    display, length = VARIANTS[variant]
    if length == WINDOW:
        return inputs.windows, display
    return recording_windows(inputs.recordings, inputs.candidates, length), display


def cached_embedding(
    inputs: VisionInputs,
    pretrained: bool,
    seed: int = 0,
    size: int = SIZE,
    variant: str | None = None,
) -> pd.DataFrame:
    name = "pretrained" if pretrained else f"random_s{seed}"
    name += "" if size == SIZE else f"_{size}px"
    name += "" if variant is None else f"_{variant}"
    path = vision_dir("embeddings", f"{name}.pkl")
    if path.exists():
        return read_object(path)
    windows, display = variant_view(inputs, variant)
    frame = embedding(windows, pretrained, seed, replace(display, size=size))
    write_object(frame, path)
    return frame


def variant_models(inputs: VisionInputs, variant: str, seeds: Sequence[int] = SEEDS) -> dict:
    """The image models again on one rendering variant: no blank band, tight crop, or both."""
    pretrained = cached_embedding(inputs, True, variant=variant)
    models = {
        f"image_pretrained_{variant}": (pretrained, make_model("logistic")),
        f"image_pretrained_{variant}_cv": (pretrained, tuned_logistic()),
    }
    for seed in seeds:
        models[f"image_random_{variant}_s{seed}"] = (
            cached_embedding(inputs, False, seed, variant=variant),
            make_model("logistic"),
        )
    return models


def high_resolution_models(
    inputs: VisionInputs, seeds: Sequence[int] = SEEDS, size: int = HIGH_RESOLUTION
) -> dict:
    """The image models again, rendered at `size` px so each spindle cycle spans more pixels."""
    pretrained = cached_embedding(inputs, True, size=size)
    models = {
        f"image_pretrained_{size}": (pretrained, make_model("logistic")),
        f"image_pretrained_{size}_cv": (pretrained, tuned_logistic()),
    }
    for seed in seeds:
        models[f"image_random_{size}_s{seed}"] = (
            cached_embedding(inputs, False, seed, size),
            make_model("logistic"),
        )
    return models


def logistic_models(inputs: VisionInputs, seeds: Sequence[int] = SEEDS) -> dict:
    """Name → (inputs, estimator) for every model with a logistic head."""
    cand = inputs.candidates
    pretrained = cached_embedding(inputs, True)
    models = {
        "filter": (cand[filter_features()], make_model("logistic")),
        "filter_no_votes": (cand[feature_columns((), scale_free=True)], make_model("logistic")),
        "image_pretrained": (pretrained, make_model("logistic")),
        "image_pretrained_votes": (
            pretrained.join(cand[VOTES].reset_index(drop=True)),
            make_model("logistic"),
        ),
    }
    for seed in seeds:
        models[f"image_random_s{seed}"] = (
            cached_embedding(inputs, False, seed),
            make_model("logistic"),
        )
    models["filter_no_votes_cv"] = (models["filter_no_votes"][0], tuned_logistic())
    models["image_pretrained_cv"] = (pretrained, tuned_logistic())
    for seed in seeds:
        models[f"image_random_cv_s{seed}"] = (
            cached_embedding(inputs, False, seed),
            tuned_logistic(),
        )
    return models


def tuned_logistic():
    """The repo's logistic model with its L2 strength chosen by 5-fold CV on the training rows."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegressionCV(
            Cs=np.logspace(-4, 1, 11),
            cv=5,
            scoring="neg_log_loss",
            class_weight="balanced",
            max_iter=5000,
        ),
    )


def network_models(inputs: VisionInputs, kinds: Sequence[str], seeds: Sequence[int]) -> dict:
    x = flat(inputs.windows)
    names = {"signal": "signal_cnn", "image": "image_cnn"}
    return {
        f"{names[kind]}_s{seed}": (x, nets.WindowNet(kind, seed=seed))
        for kind in kinds
        for seed in seeds
    }


def run_model(inputs: VisionInputs, name: str, x: pd.DataFrame, estimator, refresh: bool = False):
    """Cross-validated predictions of one model, cached with its per-fold fitted models."""
    path = vision_dir("predictions", f"{name}.csv")
    models_path = vision_dir("models", f"{name}.pkl")
    if path.exists() and models_path.exists() and not refresh:
        return read_table(path)
    predictions, models = cross_validate_estimator(inputs.candidates, x, estimator, inputs.missed)
    write_table(predictions.assign(model=name), path)
    write_object(models, models_path)
    return predictions


def run_comparison(
    names: Sequence[str] | None = None,
    kinds: Sequence[str] = ("signal",),
    seeds: Sequence[int] = SEEDS,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Predictions, per-excerpt scores and leaderboards against the union and expert 1.

    `refresh` drops the cached embeddings too, so everything is computed again.
    """
    inputs = load_inputs()
    if refresh:
        for path in vision_dir("embeddings").glob("*.pkl"):
            path.unlink()
    plan = {
        **logistic_models(inputs, seeds),
        **high_resolution_models(inputs, seeds),
        **{k: v for variant in VARIANTS for k, v in variant_models(inputs, variant, seeds).items()},
        **network_models(inputs, kinds, seeds),
    }
    if names is not None:
        plan = {name: plan[name] for name in names}
    for name, (x, estimator) in plan.items():
        run_model(inputs, name, x, estimator, refresh)
    return summarise(inputs)


def load_predictions() -> dict[str, pd.DataFrame]:
    folder = vision_dir("predictions")
    return {
        path.name.removesuffix(".csv"): read_table(path) for path in sorted(folder.glob("*.csv"))
    }


def summarise(inputs: VisionInputs) -> dict[str, pd.DataFrame]:
    predictions = load_predictions()
    rows, boards = [], {}
    for gold, targets in (("union", inputs.union), ("expert1", inputs.expert1)):
        scores = {name: score_predictions(p, targets) for name, p in predictions.items()}
        if gold == "expert1":
            scores["human_expert2"] = human_scores(inputs.recordings, targets)
        boards[gold] = leaderboard(scores).assign(gold=gold)
        rows += [frame.assign(model=name, gold=gold) for name, frame in scores.items()]
    outputs = {
        "leaderboard": pd.concat(boards.values(), ignore_index=True),
        "scores": pd.concat(rows, ignore_index=True),
    }
    for name, frame in outputs.items():
        write_table(frame, vision_dir(f"{name}.csv"))
    return outputs


def load_fold_models(name: str) -> dict[str, object]:
    return read_object(vision_dir("models", f"{name}.pkl"))


def default_pairs(names: Sequence[str]) -> list[tuple[str, str]]:
    """Every model against both feature filters, then the image-specific contrasts."""
    names = list(names)
    pairs = [("filter", "filter_no_votes")]
    pairs += [
        (m, base)
        for m in names
        if not m.startswith("filter")
        for base in ("filter_no_votes", "filter")
    ]
    pairs += [
        ("image_pretrained", m)
        for m in names
        if m.startswith(("signal_cnn", "image_cnn", "image_random_s"))
    ]
    if "image_pretrained_cv" in names:
        pairs += [("image_pretrained_cv", "filter_no_votes_cv")]
        pairs += [("image_pretrained_cv", m) for m in names if m.startswith("image_random_cv")]
        pairs += [("image_pretrained_cv", m) for m in names if m.startswith("signal_cnn")]
    if "image_pretrained_votes" in names:
        pairs.append(("image_pretrained_votes", "image_pretrained"))
    for suffix in (str(HIGH_RESOLUTION), *VARIANTS):
        view = f"image_pretrained_{suffix}"
        if view in names:
            pairs.append((view, "image_pretrained"))
            random_view = f"image_random_{suffix}_s"
            pairs += [(view, m) for m in names if m.startswith((random_view, "signal_cnn"))]
        if f"{view}_cv" in names:
            pairs += [(f"{view}_cv", "filter_no_votes_cv"), (f"{view}_cv", "image_pretrained_cv")]
    return pairs


def run_statistics(n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Paired bootstrap ΔF1, McNemar and per-excerpt wins against the union gold standard."""
    inputs = load_inputs()
    predictions = load_predictions()
    scores = read_table(vision_dir("scores.csv"))
    scores = scores.loc[scores["gold"] == "union"]
    table = compare(predictions, scores, default_pairs(predictions), inputs.missed, n_boot, seed)
    write_table(table, vision_dir("statistics.csv"))
    return table


def run_display(
    names: Sequence[str] = ("image_pretrained", *(f"signal_cnn_s{s}" for s in SEEDS)),
) -> dict[str, pd.DataFrame]:
    """Decisions of the image model and the 1D networks under every display of §3.6."""
    inputs = load_inputs()
    predictions = load_predictions()
    names = [name for name in names if name in predictions]
    backbones = {name: nets.resnet_backbone(True) for name in names if name == "image_pretrained"}
    sweep = display_sweep(
        inputs.recordings,
        {name: predictions[name] for name in names},
        {name: load_fold_models(name) for name in names},
        backbones,
    )
    outputs = {"display_sweep": sweep, "display_summary": flip_summary(sweep, inputs.missed)}
    for name, frame in outputs.items():
        write_table(frame, vision_dir(f"{name}.csv"))
    return outputs


def outcome(predictions: pd.DataFrame) -> pd.Series:
    keep = predictions["keep"].astype(bool)
    label = predictions["label"].astype(bool)
    names = np.select([keep & label, keep & ~label, ~keep & label], ["TP", "FP", "FN"], "TN")
    return pd.Series(names, index=predictions.index)


def run_gradcam(variant: str | None = None) -> pd.DataFrame:
    """Where each held-out map of the pretrained image model puts its evidence, with outcomes."""
    name = "image_pretrained" if variant is None else f"image_pretrained_{variant}"
    inputs = load_inputs()
    predictions = load_predictions()[name]
    backbone = nets.resnet_backbone(True)
    windows, display = variant_view(inputs, variant)
    images = render_many(windows, display)
    stacked = images
    if display.layout == "split":
        stacked = render_many(windows, replace(display, layout="stacked"))
    frames = []
    for held_out, model in load_fold_models(name).items():
        rows = np.flatnonzero((predictions["recording"] == held_out).to_numpy())
        if display.layout == "split":
            cams = split_gradcam(images[rows], backbone, model)
        else:
            cams = gradcam(images[rows], backbone, model)
        regions = evidence_regions(cams, windows[rows], stacked[rows])
        frames.append(regions.set_index(pd.Index(rows)))
    table = pd.concat(frames).sort_index()
    table = predictions[["recording", "start", "end", "label", "probability", "keep"]].join(table)
    table["outcome"] = outcome(predictions)
    suffix = "" if variant is None else f"_{variant}"
    write_table(table, vision_dir(f"gradcam_regions{suffix}.csv"))
    return table


def run_vision(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """The whole comparison, as `spindlebench run vision`: models, statistics, display, Grad-CAM."""
    outputs = run_comparison(refresh=refresh)
    outputs["statistics"] = run_statistics()
    outputs.update(run_display())
    for variant in (None, *VARIANTS):
        run_gradcam(variant)
    return outputs
