"""Command-line entry point for reproducible LinkLens experiments.

AI assistance attribution: this module was generated with OpenAI Codex
assistance and must be reviewed by the submitting student.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import ExperimentConfig
from .runner import ExperimentRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate LinkLens on one frozen domain-disjoint membership. "
            "The smoke profile verifies wiring; fast/full profiles provide evidence."
        )
    )
    parser.add_argument("--profile", choices=("smoke", "fast", "full"), default="fast")
    parser.add_argument(
        "--generation-id",
        help="Optional immutable release identifier; auto-generated when omitted.",
    )
    parser.add_argument("--data-directory", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-directory", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint-directory", type=Path, default=Path("models/checkpoints"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--tuning-epochs", type=int)
    parser.add_argument("--ablation-epochs", type=int)
    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help="Train/evaluate majority, lexical, and TF-IDF models without neural runs.",
    )
    parser.add_argument("--skip-tuning", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    overrides = {
        "data_directory": args.data_directory,
        "output_directory": args.output_directory,
        "checkpoint_directory": args.checkpoint_directory,
        "generation_id": args.generation_id,
        "device": args.device,
        "seed": args.seed,
        "run_neural": not args.baselines_only,
        "run_tuning": not args.baselines_only and not args.skip_tuning,
        "run_ablation": not args.baselines_only and not args.skip_ablation,
    }
    for name in (
        "train_limit",
        "validation_limit",
        "test_limit",
        "epochs",
        "tuning_epochs",
        "ablation_epochs",
    ):
        value = getattr(args, name)
        if value is not None:
            overrides[name] = value
    return ExperimentConfig.for_profile(args.profile, **overrides)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    result = ExperimentRunner(config).run()
    print(f"Recommended model (selected on validation): {result.recommended_model}")
    print(f"Published generation: {result.generation_id}")
    print(f"Models evaluated on held-out test: {result.model_count}")
    print(f"Comparison: {result.model_comparison_path}")
    print(f"Metrics: {result.metrics_path}")
    print(f"Application manifest: {result.manifest_path}")
    print(f"Atomic release pointer: {result.pointer_path}")
    return 0
