"""Command-line entry point: `spindlebench <command> [options]`."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from spindlebench import __version__, paths


def _download(args: argparse.Namespace) -> int:
    from spindlebench.datasets import download

    root = args.root if args.root is not None else paths.data_dir()
    if args.dataset in ("dreams", "all"):
        folder = download.download_dreams(root / "dreams", workers=args.workers)
        print(f"DREAMS spindles ready in {folder}")
    if args.dataset in ("sleep-edf", "all"):
        folder = download.download_sleep_edf(root / "sleep-edfx", workers=args.workers)
        print(f"Sleep-EDF telemetry ready in {folder}")
    if args.dataset in ("a7-example", "all"):
        folder = download.download_a7_example(root / "a7-example", workers=args.workers)
        print(f"A7 reference example ready in {folder}")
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
        "dataset", nargs="?", default="all", choices=("dreams", "sleep-edf", "a7-example", "all")
    )
    fetch.add_argument(
        "--root",
        type=Path,
        default=None,
        help="raw data folder (default: data/raw or $SPINDLEBENCH_DATA_DIR)",
    )
    fetch.add_argument("--workers", type=int, default=6, help="parallel downloads")
    fetch.set_defaults(handler=_download)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    level = logging.WARNING - 10 * min(args.verbose, 2)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return int(args.handler(args))
