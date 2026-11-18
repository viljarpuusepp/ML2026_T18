"""Run a trajectory cleanup pipeline with JSON configuration."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from trajectory_cleanup.config import ProjectConfig
from trajectory_cleanup.pipelines import PredictionPipeline, TrainingPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", choices=("train", "predict"))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "configs/truth_v5.json",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=JSON",
        help="Override a configuration value; strings must be valid JSON strings.",
    )
    args = parser.parse_args()
    config = ProjectConfig.load(args.config, args.set)
    pipeline = (
        TrainingPipeline(config)
        if args.pipeline == "train"
        else PredictionPipeline(config)
    )
    pipeline.run()


if __name__ == "__main__":
    main()
