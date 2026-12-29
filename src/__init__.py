"""CIFAR-100 Bagging CNN package."""

from .data import (
    DatasetBundle,
    bootstrap_sample,
    load_cifar100,
)
from .ensemble import (
    BaggingResult,
    MemberResult,
    ensemble_predict_proba,
    evaluate_ensemble,
    evaluate_ensemble_scaling,
    hard_vote_predictions,
    soft_vote_predictions,
    top_k_accuracy,
)
from .models import (
    HETEROGENEOUS_CONFIGS,
    build_baseline_cnn,
    build_cnn_from_config,
    build_data_augmentation,
)
from .plots import (
    plot_accuracy_comparison,
    plot_bagging_learning_curves,
    plot_baseline_learning_curves,
    plot_ensemble_size_scaling,
)

__all__ = [
    "BaggingResult",
    "DatasetBundle",
    "HETEROGENEOUS_CONFIGS",
    "MemberResult",
    "bootstrap_sample",
    "build_baseline_cnn",
    "build_cnn_from_config",
    "build_data_augmentation",
    "ensemble_predict_proba",
    "evaluate_ensemble",
    "evaluate_ensemble_scaling",
    "hard_vote_predictions",
    "load_cifar100",
    "plot_accuracy_comparison",
    "plot_bagging_learning_curves",
    "plot_baseline_learning_curves",
    "plot_ensemble_size_scaling",
    "soft_vote_predictions",
    "top_k_accuracy",
]
