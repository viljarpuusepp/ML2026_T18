"""Run a trajectory cleanup pipeline with JSON configuration."""

from pathlib import Path
import argparse
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from trajectory_cleanup.config import ProjectConfig
from trajectory_cleanup.hmm_pipeline import HMMTrainingPipeline, HMMPredictionPipeline
from trajectory_cleanup.output_paths import available_output_path
from trajectory_cleanup.pipelines import PredictionPipeline, TrainingPipeline
from trajectory_cleanup.knn_pipeline import KNNPredictionPipeline, KNNTrainingPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pipeline",
        choices=("train", "predict", "predict-v5", "hmm-train", "hmm-predict"),
    )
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
    parser.add_argument(
        "--input", type=Path, help="Trajectory CSV; relative paths use project_root."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory; relative paths use project_root.",
    )
    args = parser.parse_args()
    config = ProjectConfig.load(args.config, args.set)
    if args.pipeline in ("train", "hmm-train") and (args.input or args.output):
        parser.error("--input and --output are only valid for prediction")
    if args.input is not None:
        config.values["paths"]["prediction_input"] = str(args.input)
    if args.output is not None:
        config.values["paths"]["prediction_output"] = str(args.output)
    if args.pipeline == "predict-v5":
        legacy_dir = config.path("v5_model_dir")
        script = legacy_dir / "predict_models.py"
        if not script.is_file():
            raise FileNotFoundError(f"Saved v5 prediction script not found: {script}")
        prediction_output = available_output_path(config.path("prediction_output"))
        print(f"Prediction output: {prediction_output}", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(script),
                str(config.path("prediction_input")),
                "--output",
                str(prediction_output),
            ],
            check=True,
        )
    elif args.pipeline in ("hmm-train", "hmm-predict"):
        pipeline = (
            HMMTrainingPipeline(config)
            if args.pipeline == "hmm-train"
            else HMMPredictionPipeline(config)
        )
        pipeline.run()
    else:
        methods = config.values["training"].get("methods")
        if methods is not None and methods != ["knn"]:
            parser.error(
                'training.methods supports ["knn"] or omission for all methods'
            )
        if methods == ["knn"]:
            pipeline = (
                KNNTrainingPipeline(config)
                if args.pipeline == "train"
                else KNNPredictionPipeline(config)
            )
        else:
            pipeline = (
                TrainingPipeline(config)
                if args.pipeline == "train"
                else PredictionPipeline(config)
            )
        pipeline.run()


if __name__ == "__main__":
    main()
