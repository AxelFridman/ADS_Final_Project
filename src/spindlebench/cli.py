"""Command-line entry point: `spindlebench <command> [options]`."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from spindlebench import __version__, paths

VISION_REQUIREMENTS = ("torch", "torchvision")
VISION_HINT = 'install the vision extra: pip install -e ".[vision]"'


def _missing_vision_packages() -> list[str]:
    return [name for name in VISION_REQUIREMENTS if importlib.util.find_spec(name) is None]


def _download(args: argparse.Namespace) -> int:
    from spindlebench.datasets import download

    root = args.root if args.root is not None else paths.data_dir()
    if args.dataset in ("dreams", "all"):
        folder = download.download_dreams(root / "dreams", workers=args.workers)
        print(f"DREAMS spindles ready in {folder}")
    if args.dataset in ("sleep-edf", "all"):
        folder = download.download_sleep_edf(root / "sleep-edfx", workers=args.workers)
        print(f"Sleep-EDF telemetry ready in {folder}")
    if args.dataset in ("sleep-cassette", "all"):
        folder = download.download_sleep_cassette(root / "sleep-edfx", workers=args.workers)
        print(f"Sleep-EDF cassette ready in {folder}")
    if args.dataset in ("a7-example", "all"):
        folder = download.download_a7_example(root / "a7-example", workers=args.workers)
        print(f"A7 reference example ready in {folder}")
    return 0


def _run(args: argparse.Namespace) -> int:
    from spindlebench import pipeline

    everything = ("dreams", "sleep-edf", "cassette", "simulation", "vision")
    targets = everything if args.target == "all" else (args.target,)
    missing = _missing_vision_packages() if "vision" in targets else []
    if missing and args.target == "vision":
        print(f"run vision needs {' and '.join(missing)}; {VISION_HINT}", file=sys.stderr)
        return 1
    if "dreams" in targets:
        pooled = pipeline.run_expert_benchmark(refresh=args.refresh)["pooled"]
        best = pooled.sort_values("f1", ascending=False).head(5)
        print(best[["variant", "precision", "recall", "f1"]].round(3).to_string(index=False))
        tuning = pipeline.run_threshold_sweeps(workers=args.workers, refresh=args.refresh)["tuning"]
        print(tuning.groupby("detector", sort=False)[["f1_default", "f1_tuned"]].mean().round(3))
    if "sleep-edf" in targets:
        channels = tuple(args.channel) if args.channel else pipeline.temazepam.CHANNELS
        artifacts = tuple(args.artifacts) if args.artifacts else pipeline.temazepam.ARTIFACT_MODES
        tables = pipeline.run_temazepam(
            channels, workers=args.workers, refresh=args.refresh, artifacts=artifacts
        )
        pipeline.temazepam_multiverse(tables["nights"])
        print(
            f"{tables['nights']['record'].nunique()} nights summarised in {pipeline.results_path('sleep-edf')}"
        )
    if "cassette" in targets:
        channels = tuple(args.channel) if args.channel else pipeline.cassette.CHANNELS
        artifacts = tuple(args.artifacts) if args.artifacts else pipeline.cassette.ARTIFACTS
        tables = pipeline.run_cassette(
            channels, workers=args.workers, refresh=args.refresh, artifacts=artifacts
        )
        pipeline.cassette_reliability(tables["nights"])
        print(
            f"{tables['nights']['record'].nunique()} cassette nights summarised in "
            f"{pipeline.results_path('sleep-edf-cassette')}"
        )
    if "simulation" in targets:
        pipeline.run_simulation_benchmark(seeds=tuple(range(args.seeds)), workers=args.workers)
        pipeline.run_virtual_trials(n_trials=args.trials, workers=args.workers)
        print(f"simulations written to {pipeline.results_path('simulation')}")
    if "vision" in targets:
        if missing:
            logging.getLogger(__name__).warning(
                "skipping vision, %s not installed; %s", " and ".join(missing), VISION_HINT
            )
        else:
            vision = importlib.import_module("spindlebench.vision.pipeline")
            board = vision.run_vision(refresh=args.refresh)["leaderboard"]
            union = board.loc[board["gold"] == "union"]
            best = union.sort_values("f1", ascending=False).head(5)
            print(best[["model", "precision", "recall", "f1"]].round(3).to_string(index=False))
            print(f"vision tables written to {pipeline.results_path('vision')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spindlebench",
        description="Benchmark automatic sleep-spindle detectors.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="more logging")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    fetch = commands.add_parser("download", help="fetch and verify the public datasets")
    fetch.add_argument(
        "dataset",
        nargs="?",
        default="all",
        choices=("dreams", "sleep-edf", "sleep-cassette", "a7-example", "all"),
    )
    fetch.add_argument(
        "--root",
        type=Path,
        default=None,
        help="raw data folder (default: data/raw or $SPINDLEBENCH_DATA_DIR)",
    )
    fetch.add_argument("--workers", type=int, default=6, help="parallel downloads")
    fetch.set_defaults(handler=_download)

    run = commands.add_parser("run", help="run a cached analysis and write tables to results/")
    run.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=("dreams", "sleep-edf", "cassette", "simulation", "vision", "all"),
    )
    run.add_argument("--workers", type=int, default=4, help="parallel processes")
    run.add_argument(
        "--refresh", action="store_true", help="ignore cached detections and vision predictions"
    )
    run.add_argument(
        "--channel", action="append", choices=("EEG Fpz-Cz", "EEG Pz-Oz"), help="Sleep-EDF channel"
    )
    run.add_argument(
        "--artifacts",
        action="append",
        choices=("kept", "rejected"),
        help="artifact epochs (default: both arms for sleep-edf, rejected for cassette)",
    )
    run.add_argument("--seeds", type=int, default=3, help="simulated recordings per grid cell")
    run.add_argument("--trials", type=int, default=20, help="virtual trials per design")
    run.set_defaults(handler=_run)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    level = logging.WARNING - 10 * min(args.verbose, 2)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return int(args.handler(args))
