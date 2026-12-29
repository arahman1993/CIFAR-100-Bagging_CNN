"""Bagging and ensemble training, voting, and evaluation utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Callable

import numpy as np
from sklearn.metrics import accuracy_score
import tensorflow as tf

from .data import DatasetBundle, bootstrap_sample


@dataclass
class MemberResult:
    """Metrics and training history for a single CNN model."""

    name: str
    params: int
    epochs_ran: int
    train_time_sec: float
    train_top1: float
    val_top1: float
    test_top1: float
    test_top5: float
    oob_top1: float | None
    history: dict[str, list[float]]

    def to_summary_dict(self) -> dict:
        """Return a JSON-serializable summary without full per-epoch curves."""
        d = asdict(self)
        d.pop("history", None)
        return d


@dataclass
class BaggingResult:
    """Aggregated evaluation results for an ensemble of CNNs."""

    experiment_name: str
    members: list[MemberResult]
    soft_vote_top1: float
    soft_vote_top5: float
    hard_vote_top1: float
    individual_mean_top1: float
    individual_std_top1: float
    best_member_top1: float
    ensemble_gain_over_mean: float
    ensemble_gain_over_best: float
    scaling_top1: list[float]
    scaling_top5: list[float]
    total_train_time_sec: float


def top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int = 5) -> float:
    """Compute Top-k classification accuracy from predicted probabilities."""
    top_k_preds = np.argsort(probs, axis=1)[:, -k:]
    matches = np.any(top_k_preds == y_true[:, None], axis=1)
    return float(np.mean(matches))


def ensemble_predict_proba(
    member_probs: list[np.ndarray],
) -> np.ndarray:
    """Average class probability distributions across ensemble members (soft voting)."""
    stacked = np.stack(member_probs, axis=0)
    return np.mean(stacked, axis=0)


def soft_vote_predictions(member_probs: list[np.ndarray]) -> np.ndarray:
    """Return class predictions via averaged softmax probabilities."""
    avg_probs = ensemble_predict_proba(member_probs)
    return np.argmax(avg_probs, axis=1)


def hard_vote_predictions(member_probs: list[np.ndarray]) -> np.ndarray:
    """Return class predictions via majority vote across member argmax labels.

    Ties are broken deterministically in favor of the highest summed probability.
    """
    n_samples, n_classes = member_probs[0].shape
    votes = np.zeros((n_samples, n_classes), dtype=np.int32)
    for probs in member_probs:
        preds = np.argmax(probs, axis=1)
        votes[np.arange(n_samples), preds] += 1
    # Tie-break using tiny scaled average probabilities so ties prefer higher confidence
    avg_probs = ensemble_predict_proba(member_probs)
    return np.argmax(votes + 1e-6 * avg_probs, axis=1)


def evaluate_ensemble_scaling(
    member_probs: list[np.ndarray],
    y_test: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Compute Top-1 and Top-5 soft-voting accuracy as ensemble size grows 1..M."""
    top1_curve: list[float] = []
    top5_curve: list[float] = []
    for k in range(1, len(member_probs) + 1):
        avg_probs = ensemble_predict_proba(member_probs[:k])
        preds = np.argmax(avg_probs, axis=1)
        top1_curve.append(float(accuracy_score(y_test, preds)))
        top5_curve.append(top_k_accuracy(y_test, avg_probs, k=5))
    return top1_curve, top5_curve


def evaluate_ensemble(
    experiment_name: str,
    member_results: list[MemberResult],
    member_probs: list[np.ndarray],
    y_test: np.ndarray,
) -> BaggingResult:
    """Compute full ensemble metrics from trained members' test probabilities."""
    avg_probs = ensemble_predict_proba(member_probs)
    soft_preds = np.argmax(avg_probs, axis=1)
    hard_preds = hard_vote_predictions(member_probs)

    soft_top1 = float(accuracy_score(y_test, soft_preds))
    soft_top5 = top_k_accuracy(y_test, avg_probs, k=5)
    hard_top1 = float(accuracy_score(y_test, hard_preds))

    indiv_scores = [m.test_top1 for m in member_results]
    mean_top1 = float(np.mean(indiv_scores))
    std_top1 = float(np.std(indiv_scores))
    best_top1 = float(np.max(indiv_scores))

    scaling_top1, scaling_top5 = evaluate_ensemble_scaling(member_probs, y_test)
    total_time = float(sum(m.train_time_sec for m in member_results))

    return BaggingResult(
        experiment_name=experiment_name,
        members=member_results,
        soft_vote_top1=soft_top1,
        soft_vote_top5=soft_top5,
        hard_vote_top1=hard_top1,
        individual_mean_top1=mean_top1,
        individual_std_top1=std_top1,
        best_member_top1=best_top1,
        ensemble_gain_over_mean=soft_top1 - mean_top1,
        ensemble_gain_over_best=soft_top1 - best_top1,
        scaling_top1=scaling_top1,
        scaling_top5=scaling_top5,
        total_train_time_sec=total_time,
    )


def _default_callbacks(patience: int) -> list[tf.keras.callbacks.Callback]:
    """Create standard LR reduction and early-stopping callbacks."""
    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(3, patience // 2),
            min_lr=1e-5,
            verbose=1,
        )
    ]
    if patience > 0:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True,
                verbose=1,
            )
        )
    return callbacks


def train_single_model(
    model_builder: Callable[[], tf.keras.Model],
    data: DatasetBundle,
    epochs: int = 50,
    batch_size: int = 128,
    seed: int = 42,
    use_bootstrap: bool = False,
    patience: int = 10,
    verbose: int = 2,
) -> tuple[MemberResult, np.ndarray]:
    """Train one CNN (optionally on a bootstrap sample) and return metrics + test probs.

    Frees Keras session memory after computing predictions so multiple ensemble
    members can be trained cleanly without GPU OOM.
    """
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    if use_bootstrap:
        x_fit, y_fit, oob_idx = bootstrap_sample(data.x_train, data.y_train, seed=seed)
    else:
        x_fit, y_fit, oob_idx = data.x_train, data.y_train, None

    model = model_builder()
    params = int(model.count_params())

    start = time.perf_counter()
    hist = model.fit(
        x_fit,
        y_fit,
        validation_data=(data.x_val, data.y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=_default_callbacks(patience=patience),
        verbose=verbose,
    )
    elapsed = time.perf_counter() - start

    train_probs = model.predict(x_fit, batch_size=batch_size, verbose=0)
    train_top1 = float(accuracy_score(y_fit, np.argmax(train_probs, axis=1)))

    val_probs = model.predict(data.x_val, batch_size=batch_size, verbose=0)
    val_top1 = float(accuracy_score(data.y_val, np.argmax(val_probs, axis=1)))

    test_probs = model.predict(data.x_test, batch_size=batch_size, verbose=0)
    test_preds = np.argmax(test_probs, axis=1)
    test_top1 = float(accuracy_score(data.y_test, test_preds))
    test_top5 = top_k_accuracy(data.y_test, test_probs, k=5)

    oob_top1: float | None = None
    if oob_idx is not None and len(oob_idx) > 0:
        oob_probs = model.predict(
            data.x_train[oob_idx], batch_size=batch_size, verbose=0
        )
        oob_top1 = float(
            accuracy_score(data.y_train[oob_idx], np.argmax(oob_probs, axis=1))
        )

    history_dict = {
        k: [float(v) for v in vals] for k, vals in hist.history.items()
    }

    result = MemberResult(
        name=model.name,
        params=params,
        epochs_ran=len(history_dict["loss"]),
        train_time_sec=float(elapsed),
        train_top1=train_top1,
        val_top1=val_top1,
        test_top1=test_top1,
        test_top5=test_top5,
        oob_top1=oob_top1,
        history=history_dict,
    )
    return result, test_probs
