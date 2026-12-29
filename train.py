#!/usr/bin/env python3
"""CLI entrypoint for CIFAR-100 Baseline CNN vs. Bagging CNN experiments.

Examples:
    # Full GPU run (recommended on Google Colab T4/L4/A100):
    python train.py --epochs 50 --n-estimators 5

    # Include the optional 5-architecture Heterogeneous Ensemble & save test probabilities:
    python train.py --epochs 50 --n-estimators 5 --include-heterogeneous --save-probs

    # Fast smoke test (CPU-friendly verification):
    python train.py --smoke-test
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.runner import ExperimentConfig, run_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and compare Baseline CNN vs. Bagging CNN on CIFAR-100."
    )
    parser.add_argument("--epochs", type=int, default=50, help="Max training epochs per model.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial Adam learning rate.")
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=5,
        help="Number of bootstrap-sampled CNN models in the Bagging ensemble.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Fraction of the 50k training set reserved for stratified validation.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="EarlyStopping patience on val_loss (0 disables early stopping).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--no-augmentation",
        action="store_true",
        help="Disable on-the-fly random flip/translation augmentation.",
    )
    parser.add_argument(
        "--include-heterogeneous",
        action="store_true",
        help="Also train the 5-architecture Heterogeneous CNN Ensemble for comparison.",
    )
    parser.add_argument(
        "--save-probs",
        action="store_true",
        help="Save compressed float16 test-set probability arrays to results/predictions.npz.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a tiny fast subset (2 epochs, 2 estimators, 1000 train / 200 test samples) to verify the pipeline.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write metrics.json (and optional predictions.npz).",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=Path("assets"),
        help="Directory to write generated PNG plots.",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=2,
        help="Keras fit verbosity (0=silent, 1=progress bar, 2=one line per epoch).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_estimators=args.n_estimators,
        val_fraction=args.val_fraction,
        patience=args.patience,
        seed=args.seed,
        use_augmentation=not args.no_augmentation,
        include_heterogeneous=args.include_heterogeneous,
        smoke_test=args.smoke_test,
        save_probs=args.save_probs,
        results_dir=args.results_dir,
        assets_dir=args.assets_dir,
        verbose=args.verbose,
    )
    run_experiments(config)


if __name__ == "__main__":
    main()
