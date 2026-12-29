"""Data loading, preprocessing, and bootstrap sampling for CIFAR-100."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import tensorflow as tf

NUM_CLASSES = 100
INPUT_SHAPE = (32, 32, 3)


@dataclass(frozen=True)
class DatasetBundle:
    """Container for preprocessed CIFAR-100 splits.

    Attributes:
        x_train: Training images normalized to [0, 1], shape (N_train, 32, 32, 3).
        y_train: Integer class labels for training, shape (N_train,).
        x_val: Validation images normalized to [0, 1], shape (N_val, 32, 32, 3).
        y_val: Integer class labels for validation, shape (N_val,).
        x_test: Official test images normalized to [0, 1], shape (N_test, 32, 32, 3).
        y_test: Integer class labels for testing, shape (N_test,).
    """

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def load_cifar100(
    val_fraction: float = 0.1,
    seed: int = 42,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> DatasetBundle:
    """Load CIFAR-100, normalize pixels to [0, 1], and create a stratified validation split.

    Args:
        val_fraction: Fraction of the 50,000 training images held out for validation.
        seed: Random seed for the stratified train/validation split.
        max_train_samples: Optional cap on training+validation samples (useful for smoke tests).
        max_test_samples: Optional cap on test samples (useful for smoke tests).

    Returns:
        DatasetBundle with float32 images in [0, 1] and 1D int64 labels.
    """
    (x_full, y_full), (x_test, y_test) = tf.keras.datasets.cifar100.load_data(
        label_mode="fine"
    )
    y_full = y_full.reshape(-1).astype(np.int64)
    y_test = y_test.reshape(-1).astype(np.int64)

    if max_train_samples is not None and max_train_samples < len(x_full):
        splitter = StratifiedShuffleSplit(
            n_splits=1, train_size=max_train_samples, random_state=seed
        )
        subset_idx, _ = next(splitter.split(x_full, y_full))
        x_full, y_full = x_full[subset_idx], y_full[subset_idx]

    if max_test_samples is not None and max_test_samples < len(x_test):
        splitter = StratifiedShuffleSplit(
            n_splits=1, train_size=max_test_samples, random_state=seed
        )
        subset_idx, _ = next(splitter.split(x_test, y_test))
        x_test, y_test = x_test[subset_idx], y_test[subset_idx]

    x_full = x_full.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    val_splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_fraction, random_state=seed
    )
    train_idx, val_idx = next(val_splitter.split(x_full, y_full))

    return DatasetBundle(
        x_train=x_full[train_idx],
        y_train=y_full[train_idx],
        x_val=x_full[val_idx],
        y_val=y_full[val_idx],
        x_test=x_test,
        y_test=y_test,
    )


def bootstrap_sample(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw a bootstrap sample (sampling with replacement) of equal size to x.

    Args:
        x: Feature array of shape (N, ...).
        y: Label array of shape (N,).
        seed: Random seed controlling bootstrap sampling.

    Returns:
        Tuple of (x_boot, y_boot, oob_indices), where oob_indices are the indices
        of out-of-bag samples not drawn in this bootstrap replicate (~36.8% of N).
    """
    rng = np.random.default_rng(seed)
    n_samples = len(x)
    indices = rng.integers(0, n_samples, size=n_samples)
    in_bag_mask = np.zeros(n_samples, dtype=bool)
    in_bag_mask[indices] = True
    oob_indices = np.flatnonzero(~in_bag_mask)
    return x[indices], y[indices], oob_indices
