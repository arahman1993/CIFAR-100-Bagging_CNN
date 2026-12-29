#!/usr/bin/env python3
"""Run CIFAR-100 Baseline CNN, Bagging CNN, and optional Heterogeneous CNN experiments.

Examples:
    # Full GPU run (recommended on Google Colab T4/L4/A100):
    python train.py --epochs 50 --n-estimators 5 --include-heterogeneous

    # Fast smoke test (CPU-friendly verification):
    python train.py --smoke-test
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import tensorflow as tf

from src.data import load_cifar100
from src.ensemble import (
    BaggingResult,
    MemberResult,
    evaluate_ensemble,
    train_single_model,
)
from src.models import (
    HETEROGENEOUS_CONFIGS,
    build_baseline_cnn,
    build_cnn_from_config,
)
from src.plots import (
    plot_accuracy_comparison,
    plot_bagging_learning_curves,
    plot_baseline_learning_curves,
    plot_ensemble_size_scaling,
)


def detect_hardware() -> dict:
    """Return a short summary of the active TensorFlow compute environment."""
    gpus = tf.config.list_physical_devices("GPU")
    gpu_names: list[str] = []
    for gpu in gpus:
        try:
            details = tf.config.experimental.get_device_details(gpu)
            gpu_names.append(details.get("device_name", gpu.name))
        except Exception:
            gpu_names.append(gpu.name)
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "accelerator": ", ".join(gpu_names) if gpu_names else "CPU",
        "num_gpus": len(gpus),
    }


def _bagging_to_dict(result: BaggingResult) -> dict:
    return {
        "experiment_name": result.experiment_name,
        "soft_vote_top1": result.soft_vote_top1,
        "soft_vote_top5": result.soft_vote_top5,
        "hard_vote_top1": result.hard_vote_top1,
        "individual_mean_top1": result.individual_mean_top1,
        "individual_std_top1": result.individual_std_top1,
        "best_member_top1": result.best_member_top1,
        "ensemble_gain_over_mean": result.ensemble_gain_over_mean,
        "ensemble_gain_over_best": result.ensemble_gain_over_best,
        "scaling_top1": result.scaling_top1,
        "scaling_top5": result.scaling_top5,
        "total_train_time_sec": result.total_train_time_sec,
        "members": [m.to_summary_dict() for m in result.members],
    }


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
        "--smoke-test",
        action="store_true",
        help="Run a tiny fast subset (2 epochs, 2 estimators, 1000 train / 200 test samples) to verify the pipeline.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write metrics.json.",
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

    if args.smoke_test:
        epochs = 2
        n_estimators = 2
        max_train = 1000
        max_test = 200
        patience = 0
    else:
        epochs = args.epochs
        n_estimators = args.n_estimators
        max_train = None
        max_test = None
        patience = args.patience

    use_augmentation = not args.no_augmentation
    hw = detect_hardware()
    print(f"Environment: Python {hw['python']} | TensorFlow {hw['tensorflow']} | {hw['accelerator']}")

    print("Loading CIFAR-100 dataset...")
    data = load_cifar100(
        val_fraction=args.val_fraction,
        seed=args.seed,
        max_train_samples=max_train,
        max_test_samples=max_test,
    )
    print(
        f"Splits -> train: {data.x_train.shape}, val: {data.x_val.shape}, test: {data.x_test.shape}"
    )

    # 1. Baseline Single CNN (trained on full training split without bootstrap resampling)
    print("\n=== [1/2] Training Baseline Single CNN ===")
    baseline_result, _ = train_single_model(
        model_builder=lambda: build_baseline_cnn(
            name="baseline_cnn",
            learning_rate=args.lr,
            use_augmentation=use_augmentation,
        ),
        data=data,
        epochs=epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        use_bootstrap=False,
        patience=patience,
        verbose=args.verbose,
    )
    print(
        f"Baseline CNN -> Test Top-1: {baseline_result.test_top1 * 100:.2f}% | "
        f"Top-5: {baseline_result.test_top5 * 100:.2f}% | Time: {baseline_result.train_time_sec:.1f}s"
    )

    # 2. Bagging CNN Ensemble (true bootstrap sampling with replacement)
    print(f"\n=== [2/2] Training Bagging CNN Ensemble ({n_estimators} bootstrap models) ===")
    bag_members: list[MemberResult] = []
    bag_probs = []
    for idx in range(n_estimators):
        member_seed = args.seed + 100 + idx
        member_name = f"bagging_cnn_{idx + 1}"
        print(f"\n--- Training {member_name} (seed={member_seed}) ---")
        m_res, m_probs = train_single_model(
            model_builder=lambda n=member_name: build_baseline_cnn(
                name=n,
                learning_rate=args.lr,
                use_augmentation=use_augmentation,
            ),
            data=data,
            epochs=epochs,
            batch_size=args.batch_size,
            seed=member_seed,
            use_bootstrap=True,
            patience=patience,
            verbose=args.verbose,
        )
        bag_members.append(m_res)
        bag_probs.append(m_probs)
        oob_str = f" | OOB Top-1: {m_res.oob_top1 * 100:.2f}%" if m_res.oob_top1 is not None else ""
        print(
            f"{member_name} -> Test Top-1: {m_res.test_top1 * 100:.2f}% | "
            f"Top-5: {m_res.test_top5 * 100:.2f}%{oob_str} | Time: {m_res.train_time_sec:.1f}s"
        )

    bagging_result = evaluate_ensemble(
        experiment_name="bagging_cnn",
        member_results=bag_members,
        member_probs=bag_probs,
        y_test=data.y_test,
    )
    print(
        f"\nBagging CNN Summary -> "
        f"Soft-Vote Top-1: {bagging_result.soft_vote_top1 * 100:.2f}% | "
        f"Top-5: {bagging_result.soft_vote_top5 * 100:.2f}% | "
        f"Hard-Vote Top-1: {bagging_result.hard_vote_top1 * 100:.2f}% | "
        f"Members Mean±Std: {bagging_result.individual_mean_top1 * 100:.2f}% ± "
        f"{bagging_result.individual_std_top1 * 100:.2f}%"
    )

    # 3. Optional Heterogeneous CNN Ensemble (modernized 5-architecture ensemble from original project)
    hetero_result: BaggingResult | None = None
    if args.include_heterogeneous:
        configs = HETEROGENEOUS_CONFIGS[:n_estimators] if args.smoke_test else HETEROGENEOUS_CONFIGS
        print(f"\n=== [Bonus] Training Heterogeneous CNN Ensemble ({len(configs)} architectures) ===")
        h_members: list[MemberResult] = []
        h_probs = []
        for idx, cfg in enumerate(configs):
            member_seed = args.seed + 200 + idx
            print(f"\n--- Training {cfg.name} (filters={cfg.block_filters}, dense={cfg.dense_units}) ---")
            m_res, m_probs = train_single_model(
                model_builder=lambda c=cfg: build_cnn_from_config(
                    c,
                    learning_rate=args.lr,
                    use_augmentation=use_augmentation,
                ),
                data=data,
                epochs=epochs,
                batch_size=args.batch_size,
                seed=member_seed,
                use_bootstrap=True,
                patience=patience,
                verbose=args.verbose,
            )
            h_members.append(m_res)
            h_probs.append(m_probs)
            print(
                f"{cfg.name} -> Test Top-1: {m_res.test_top1 * 100:.2f}% | "
                f"Top-5: {m_res.test_top5 * 100:.2f}% | Time: {m_res.train_time_sec:.1f}s"
            )
        hetero_result = evaluate_ensemble(
            experiment_name="heterogeneous_cnn",
            member_results=h_members,
            member_probs=h_probs,
            y_test=data.y_test,
        )
        print(
            f"\nHeterogeneous CNN Summary -> "
            f"Soft-Vote Top-1: {hetero_result.soft_vote_top1 * 100:.2f}% | "
            f"Top-5: {hetero_result.soft_vote_top5 * 100:.2f}%"
        )

    # Save metrics JSON
    args.results_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "is_smoke_test": bool(args.smoke_test),
        "hardware": hw,
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "optimizer": "Adam",
            "n_estimators": n_estimators,
            "val_fraction": args.val_fraction,
            "patience": patience,
            "use_augmentation": use_augmentation,
            "seed": args.seed,
            "n_train": int(len(data.x_train)),
            "n_val": int(len(data.x_val)),
            "n_test": int(len(data.x_test)),
        },
        "baseline": baseline_result.to_summary_dict(),
        "bagging": _bagging_to_dict(bagging_result),
        "heterogeneous": _bagging_to_dict(hetero_result) if hetero_result is not None else None,
    }
    metrics_path = args.results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved metrics to {metrics_path}")

    # Generate plots
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    p1 = plot_baseline_learning_curves(
        baseline_result, args.assets_dir / "baseline_learning_curves.png"
    )
    p2 = plot_bagging_learning_curves(
        bagging_result, args.assets_dir / "bagging_learning_curves.png"
    )
    p3 = plot_accuracy_comparison(
        baseline_result,
        bagging_result,
        args.assets_dir / "accuracy_comparison.png",
        heterogeneous=hetero_result,
    )
    p4 = plot_ensemble_size_scaling(
        bagging_result,
        baseline_result,
        args.assets_dir / "ensemble_size_scaling.png",
    )
    print(f"Saved plots:\n  - {p1}\n  - {p2}\n  - {p3}\n  - {p4}")


if __name__ == "__main__":
    main()
