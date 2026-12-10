"""Run the vision comparison on DREAMS: ``python -m spindlebench.vision [steps…]``."""

from __future__ import annotations

import argparse

STEPS = ("comparison", "statistics", "display", "gradcam")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m spindlebench.vision")
    parser.add_argument("steps", nargs="*", choices=STEPS, default=list(STEPS))
    parser.add_argument("--image-cnn", action="store_true", help="also train the small image CNN")
    parser.add_argument("--refresh", action="store_true", help="recompute cached predictions")
    args = parser.parse_args(argv)
    from spindlebench.vision import pipeline

    for step in args.steps:
        if step == "comparison":
            kinds = ("signal", "image") if args.image_cnn else ("signal",)
            print(pipeline.run_comparison(kinds=kinds, refresh=args.refresh)["leaderboard"])
        elif step == "statistics":
            print(pipeline.run_statistics())
        elif step == "display":
            print(pipeline.run_display()["display_summary"])
        else:
            for variant in (None, *pipeline.VARIANTS):
                regions = pipeline.run_gradcam(variant)
                print(variant or "stacked", regions.groupby("outcome").mean(numeric_only=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
