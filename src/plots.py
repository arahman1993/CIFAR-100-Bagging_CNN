"""Plotting utilities for CIFAR-100 Bagging CNN experiments."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .ensemble import BaggingResult, MemberResult


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#cccccc",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
        }
    )


def plot_baseline_learning_curves(
    baseline: MemberResult,
    output_path: str | Path,
) -> Path:
    """Plot training vs. validation loss and accuracy curves for the Baseline CNN."""
    _apply_style()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = np.arange(1, len(baseline.history["loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)

    ax_loss.plot(epochs, baseline.history["loss"], label="Train Loss", lw=2, color="#2563eb")
    ax_loss.plot(
        epochs, baseline.history["val_loss"], label="Val Loss", lw=2, color="#dc2626"
    )
    ax_loss.set_title("Baseline CNN — Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Sparse Categorical Cross-Entropy")
    ax_loss.legend()

    ax_acc.plot(
        epochs,
        np.array(baseline.history["accuracy"]) * 100,
        label="Train Top-1",
        lw=2,
        color="#2563eb",
    )
    ax_acc.plot(
        epochs,
        np.array(baseline.history["val_accuracy"]) * 100,
        label="Val Top-1",
        lw=2,
        color="#16a34a",
    )
    ax_acc.axhline(
        baseline.test_top1 * 100,
        ls="--",
        color="#7c3aed",
        lw=1.5,
        label=f"Test Top-1 ({baseline.test_top1 * 100:.2f}%)",
    )
    ax_acc.set_title("Baseline CNN — Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.legend()

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_bagging_learning_curves(
    bagging: BaggingResult,
    output_path: str | Path,
) -> Path:
    """Plot validation loss and accuracy curves across all Bagging CNN members."""
    _apply_style()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(bagging.members)))

    for member, color in zip(bagging.members, colors):
        epochs = np.arange(1, len(member.history["val_loss"]) + 1)
        ax_loss.plot(
            epochs,
            member.history["val_loss"],
            label=f"{member.name} (test {member.test_top1 * 100:.1f}%)",
            lw=1.8,
            color=color,
            alpha=0.9,
        )
        ax_acc.plot(
            epochs,
            np.array(member.history["val_accuracy"]) * 100,
            label=member.name,
            lw=1.8,
            color=color,
            alpha=0.9,
        )

    ax_acc.axhline(
        bagging.soft_vote_top1 * 100,
        ls="--",
        color="#111827",
        lw=2,
        label=f"Ensemble Soft-Vote ({bagging.soft_vote_top1 * 100:.2f}%)",
    )

    ax_loss.set_title("Bagging CNN Members — Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Validation Loss")
    ax_loss.legend(fontsize=8.5)

    ax_acc.set_title("Bagging CNN Members — Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Validation Accuracy (%)")
    ax_acc.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_accuracy_comparison(
    baseline: MemberResult,
    bagging: BaggingResult,
    output_path: str | Path,
    heterogeneous: BaggingResult | None = None,
) -> Path:
    """Plot a side-by-side comparison of Baseline CNN vs. Bagging (and optional Heterogeneous) Ensembles."""
    _apply_style()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [
        "Baseline\nCNN",
        "Bagging\nMembers Mean",
        "Bagging\nBest Member",
        "Bagging CNN\n(Hard Vote)",
        "Bagging CNN\n(Soft Vote)",
    ]
    top1_vals = [
        baseline.test_top1 * 100,
        bagging.individual_mean_top1 * 100,
        bagging.best_member_top1 * 100,
        bagging.hard_vote_top1 * 100,
        bagging.soft_vote_top1 * 100,
    ]
    bar_colors = ["#64748b", "#93c5fd", "#3b82f6", "#10b981", "#059669"]

    if heterogeneous is not None:
        labels.extend(["Hetero.\nMembers Mean", "Hetero. CNN\n(Soft Vote)"])
        top1_vals.extend(
            [
                heterogeneous.individual_mean_top1 * 100,
                heterogeneous.soft_vote_top1 * 100,
            ]
        )
        bar_colors.extend(["#fdba74", "#ea580c"])

    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 1.4), 5.0), dpi=160)
    x = np.arange(len(labels))
    bars = ax.bar(x, top1_vals, color=bar_colors, edgecolor="#1f2937", linewidth=0.7, width=0.62)

    for bar, val in zip(bars, top1_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.8,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("CIFAR-100 Test Top-1 Accuracy (%)")
    ax.set_title("Model & Ensemble Test Accuracy Comparison on CIFAR-100")
    ax.set_ylim(0, min(100, max(top1_vals) + 10))

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_ensemble_size_scaling(
    bagging: BaggingResult,
    baseline: MemberResult,
    output_path: str | Path,
) -> Path:
    """Plot Top-1 and Top-5 test accuracy as Bagging ensemble size increases from 1 to M."""
    _apply_style()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sizes = np.arange(1, len(bagging.scaling_top1) + 1)
    top1 = np.array(bagging.scaling_top1) * 100
    top5 = np.array(bagging.scaling_top5) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)

    ax1.plot(sizes, top1, marker="o", lw=2.2, color="#059669", label="Bagging Ensemble")
    ax1.axhline(
        baseline.test_top1 * 100,
        ls="--",
        color="#64748b",
        lw=1.6,
        label=f"Single Baseline ({baseline.test_top1 * 100:.2f}%)",
    )
    for s, v in zip(sizes, top1):
        ax1.annotate(f"{v:.2f}%", (s, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax1.set_xticks(sizes)
    ax1.set_xlabel("Number of Bagging Estimators")
    ax1.set_ylabel("Test Top-1 Accuracy (%)")
    ax1.set_title("Top-1 Accuracy vs. Ensemble Size")
    ax1.legend()

    ax2.plot(sizes, top5, marker="s", lw=2.2, color="#2563eb", label="Bagging Ensemble")
    ax2.axhline(
        baseline.test_top5 * 100,
        ls="--",
        color="#64748b",
        lw=1.6,
        label=f"Single Baseline ({baseline.test_top5 * 100:.2f}%)",
    )
    for s, v in zip(sizes, top5):
        ax2.annotate(f"{v:.2f}%", (s, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax2.set_xticks(sizes)
    ax2.set_xlabel("Number of Bagging Estimators")
    ax2.set_ylabel("Test Top-5 Accuracy (%)")
    ax2.set_title("Top-5 Accuracy vs. Ensemble Size")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
