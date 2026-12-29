"""Shared experiment runner used by both train.py CLI and the Colab notebook."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np
import tensorflow as tf

from .data import load_cifar100
from .ensemble import (
    BaggingResult,
    MemberResult,
    evaluate_ensemble,
    train_single_model,
)
from .models import (
    HETEROGENEOUS_CONFIGS,
    build_baseline_cnn,
    build_cnn_from_config,
)
from .plots import (
    plot_accuracy_comparison,
    plot_bagging_learning_curves,
    plot_baseline_learning_curves,
    plot_ensemble_size_scaling,
)


@dataclass
class ExperimentConfig:
    """Configuration for a full Baseline + Bagging (+ optional Heterogeneous) run."""

    epochs: int = 50
    batch_size: int = 128
    lr: float = 1e-3
    n_estimators: int = 5
    val_fraction: float = 0.1
    patience: int = 10
    seed: int = 42
    use_augmentation: bool = True
    include_heterogeneous: bool = False
    smoke_test: bool = False
    save_probs: bool = False
    results_dir: Path = Path("results")
    assets_dir: Path = Path("assets")
    verbose: int = 2


@dataclass
class ExperimentOutputs:
    """Artifacts and in-memory results produced by run_experiments."""

    payload: dict
    metrics_path: Path
    plot_paths: list[Path]
    probs_path: Path | None
    baseline: MemberResult
    bagging: BaggingResult
    heterogeneous: BaggingResult | None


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


def run_experiments(config: ExperimentConfig) -> ExperimentOutputs:
    """Run Baseline CNN, Bagging CNN, and optional Heterogeneous CNN experiments."""
    if config.smoke_test:
        epochs = 2
        n_estimators = 2
        max_train = 1000
        max_test = 200
        patience = 0
    else:
        epochs = config.epochs
        n_estimators = config.n_estimators
        max_train = None
        max_test = None
        patience = config.patience

    hw = detect_hardware()
    print(
        f"Environment: Python {hw['python']} | TensorFlow {hw['tensorflow']} | {hw['accelerator']}"
    )

    print("Loading CIFAR-100 dataset...")
    data = load_cifar100(
        val_fraction=config.val_fraction,
        seed=config.seed,
        max_train_samples=max_train,
        max_test_samples=max_test,
    )
    print(
        f"Splits -> train: {data.x_train.shape}, val: {data.x_val.shape}, test: {data.x_test.shape}"
    )

    # 1. Baseline Single CNN
    print("\n=== [1/2] Training Baseline Single CNN ===")
    baseline_result, baseline_probs = train_single_model(
        model_builder=lambda: build_baseline_cnn(
            name="baseline_cnn",
            learning_rate=config.lr,
            use_augmentation=config.use_augmentation,
        ),
        data=data,
        epochs=epochs,
        batch_size=config.batch_size,
        seed=config.seed,
        use_bootstrap=False,
        patience=patience,
        verbose=config.verbose,
    )
    print(
        f"Baseline CNN -> Test Top-1: {baseline_result.test_top1 * 100:.2f}% | "
        f"Top-5: {baseline_result.test_top5 * 100:.2f}% | Time: {baseline_result.train_time_sec:.1f}s"
    )

    # 2. Bagging CNN Ensemble (bootstrap sampling with replacement)
    print(
        f"\n=== [2/2] Training Bagging CNN Ensemble ({n_estimators} bootstrap models) ==="
    )
    bag_members: list[MemberResult] = []
    bag_probs: list[np.ndarray] = []
    for idx in range(n_estimators):
        member_seed = config.seed + 100 + idx
        member_name = f"bagging_cnn_{idx + 1}"
        print(f"\n--- Training {member_name} (seed={member_seed}) ---")
        m_res, m_probs = train_single_model(
            model_builder=lambda n=member_name: build_baseline_cnn(
                name=n,
                learning_rate=config.lr,
                use_augmentation=config.use_augmentation,
            ),
            data=data,
            epochs=epochs,
            batch_size=config.batch_size,
            seed=member_seed,
            use_bootstrap=True,
            patience=patience,
            verbose=config.verbose,
        )
        bag_members.append(m_res)
        bag_probs.append(m_probs)
        oob_str = (
            f" | OOB Top-1: {m_res.oob_top1 * 100:.2f}%"
            if m_res.oob_top1 is not None
            else ""
        )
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

    # 3. Optional Heterogeneous CNN Ensemble
    hetero_result: BaggingResult | None = None
    h_probs: list[np.ndarray] = []
    if config.include_heterogeneous:
        configs = (
            HETEROGENEOUS_CONFIGS[:n_estimators]
            if config.smoke_test
            else HETEROGENEOUS_CONFIGS
        )
        print(
            f"\n=== [Bonus] Training Heterogeneous CNN Ensemble ({len(configs)} architectures) ==="
        )
        h_members: list[MemberResult] = []
        for idx, cfg in enumerate(configs):
            member_seed = config.seed + 200 + idx
            print(
                f"\n--- Training {cfg.name} (filters={cfg.block_filters}, dense={cfg.dense_units}) ---"
            )
            m_res, m_probs = train_single_model(
                model_builder=lambda c=cfg: build_cnn_from_config(
                    c,
                    learning_rate=config.lr,
                    use_augmentation=config.use_augmentation,
                ),
                data=data,
                epochs=epochs,
                batch_size=config.batch_size,
                seed=member_seed,
                use_bootstrap=True,
                patience=patience,
                verbose=config.verbose,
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
    results_dir = Path(config.results_dir)
    assets_dir = Path(config.assets_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "is_smoke_test": bool(config.smoke_test),
        "train_eval_mode": "inference",
        "hardware": hw,
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.lr,
            "optimizer": "Adam",
            "n_estimators": n_estimators,
            "val_fraction": config.val_fraction,
            "patience": patience,
            "use_augmentation": config.use_augmentation,
            "seed": config.seed,
            "n_train": int(len(data.x_train)),
            "n_val": int(len(data.x_val)),
            "n_test": int(len(data.x_test)),
        },
        "baseline": baseline_result.to_summary_dict(),
        "bagging": _bagging_to_dict(bagging_result),
        "heterogeneous": (
            _bagging_to_dict(hetero_result) if hetero_result is not None else None
        ),
    }
    metrics_path = results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved metrics to {metrics_path}")

    probs_path: Path | None = None
    if config.save_probs:
        probs_path = results_dir / "predictions.npz"
        arrays = {
            "y_test": data.y_test,
            "baseline_probs": baseline_probs.astype(np.float16),
            "bagging_probs": np.stack(bag_probs, axis=0).astype(np.float16),
        }
        if h_probs:
            arrays["heterogeneous_probs"] = np.stack(h_probs, axis=0).astype(np.float16)
        np.savez_compressed(probs_path, **arrays)
        print(f"Saved test probabilities to {probs_path}")

    # Generate plots
    plot_paths = [
        plot_baseline_learning_curves(
            baseline_result, assets_dir / "baseline_learning_curves.png"
        ),
        plot_bagging_learning_curves(
            bagging_result, assets_dir / "bagging_learning_curves.png"
        ),
        plot_accuracy_comparison(
            baseline_result,
            bagging_result,
            assets_dir / "accuracy_comparison.png",
            heterogeneous=hetero_result,
        ),
        plot_ensemble_size_scaling(
            bagging_result,
            baseline_result,
            assets_dir / "ensemble_size_scaling.png",
        ),
    ]
    print("Saved plots:\n" + "\n".join(f"  - {p}" for p in plot_paths))

    return ExperimentOutputs(
        payload=payload,
        metrics_path=metrics_path,
        plot_paths=plot_paths,
        probs_path=probs_path,
        baseline=baseline_result,
        bagging=bagging_result,
        heterogeneous=hetero_result,
    )
