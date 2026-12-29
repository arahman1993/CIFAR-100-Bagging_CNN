#!/usr/bin/env python3
"""Update the Results section in README.md directly from results/metrics.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

START_MARKER = "<!-- RESULTS:START -->"
END_MARKER = "<!-- RESULTS:END -->"


def _pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.2f}%"


def _fmt_time(sec: float) -> str:
    if sec >= 60:
        mins = int(sec // 60)
        rem = sec % 60
        return f"{mins}m {rem:.1f}s"
    return f"{sec:.1f}s"


def render_results_markdown(metrics: dict) -> str:
    hp = metrics["hyperparameters"]
    hw = metrics["hardware"]
    base = metrics["baseline"]
    bag = metrics["bagging"]
    hetero = metrics.get("heterogeneous")

    lines: list[str] = []
    if metrics.get("is_smoke_test"):
        lines.append(
            "> **Note:** The numbers below are from a quick `--smoke-test` run. "
            "Run `python train.py --epochs 50 --n-estimators 5 --include-heterogeneous` "
            "on a GPU (e.g., Google Colab T4) and re-run `python scripts/update_readme.py` "
            "to populate full benchmark results.\n"
        )

    lines.append(
        f"**Run Configuration:** {hp['epochs']} max epochs · batch size `{hp['batch_size']}` · "
        f"Adam (`lr={hp['learning_rate']}`) · {hp['n_estimators']} bootstrap estimators · "
        f"augmentation={'on' if hp['use_augmentation'] else 'off'} · "
        f"hardware: `{hw['accelerator']}` (TensorFlow `{hw['tensorflow']}`)\n"
    )

    lines.append("### Overall Model Comparison\n")
    lines.append(
        "| Model / Ensemble | Test Top-1 | Test Top-5 | Δ vs. Baseline Top-1 | Total Train Time |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: |")

    base_top1 = base["test_top1"]
    lines.append(
        f"| **Baseline Single CNN** | {_pct(base_top1)} | {_pct(base['test_top5'])} | — | {_fmt_time(base['train_time_sec'])} |"
    )
    lines.append(
        f"| Bagging Members (Mean ± Std) | {_pct(bag['individual_mean_top1'])} ± {_pct(bag['individual_std_top1'])} | — | {(bag['individual_mean_top1'] - base_top1) * 100:+.2f}% | {_fmt_time(bag['total_train_time_sec'])} |"
    )
    lines.append(
        f"| **Bagging CNN (Hard Vote)** | {_pct(bag['hard_vote_top1'])} | — | {(bag['hard_vote_top1'] - base_top1) * 100:+.2f}% | {_fmt_time(bag['total_train_time_sec'])} |"
    )
    lines.append(
        f"| **Bagging CNN (Soft Vote)** | **{_pct(bag['soft_vote_top1'])}** | **{_pct(bag['soft_vote_top5'])}** | **{(bag['soft_vote_top1'] - base_top1) * 100:+.2f}%** | {_fmt_time(bag['total_train_time_sec'])} |"
    )

    if hetero is not None:
        lines.append(
            f"| Heterogeneous CNN Members (Mean ± Std) | {_pct(hetero['individual_mean_top1'])} ± {_pct(hetero['individual_std_top1'])} | — | {(hetero['individual_mean_top1'] - base_top1) * 100:+.2f}% | {_fmt_time(hetero['total_train_time_sec'])} |"
        )
        lines.append(
            f"| **Heterogeneous CNN (Soft Vote)** | **{_pct(hetero['soft_vote_top1'])}** | **{_pct(hetero['soft_vote_top5'])}** | **{(hetero['soft_vote_top1'] - base_top1) * 100:+.2f}%** | {_fmt_time(hetero['total_train_time_sec'])} |"
        )

    lines.append("\n### Individual Bagging Member Breakdown\n")
    lines.append(
        "| Member | Params | Epochs | Train Top-1 | Val Top-1 | OOB Top-1 | Test Top-1 | Test Top-5 | Time |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in bag["members"]:
        lines.append(
            f"| `{m['name']}` | {m['params']:,} | {m['epochs_ran']} | "
            f"{_pct(m['train_top1'])} | {_pct(m['val_top1'])} | {_pct(m.get('oob_top1'))} | "
            f"{_pct(m['test_top1'])} | {_pct(m['test_top5'])} | {_fmt_time(m['train_time_sec'])} |"
        )

    if hetero is not None:
        lines.append("\n### Individual Heterogeneous Ensemble Member Breakdown\n")
        lines.append(
            "| Member | Params | Epochs | Train Top-1 | Val Top-1 | Test Top-1 | Test Top-5 | Time |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m in hetero["members"]:
            lines.append(
                f"| `{m['name']}` | {m['params']:,} | {m['epochs_ran']} | "
                f"{_pct(m['train_top1'])} | {_pct(m['val_top1'])} | "
                f"{_pct(m['test_top1'])} | {_pct(m['test_top5'])} | {_fmt_time(m['train_time_sec'])} |"
            )

    lines.append("\n### Visual Analysis\n")
    lines.append("![Accuracy Comparison](assets/accuracy_comparison.png)\n")
    lines.append("![Ensemble Size Scaling](assets/ensemble_size_scaling.png)\n")
    lines.append("![Baseline Learning Curves](assets/baseline_learning_curves.png)\n")
    lines.append("![Bagging Learning Curves](assets/bagging_learning_curves.png)\n")

    gain_base = (bag["soft_vote_top1"] - base_top1) * 100
    gain_best = bag["ensemble_gain_over_best"] * 100
    gain_mean = bag["ensemble_gain_over_mean"] * 100
    lines.append("### Key Takeaways\n")
    lines.append(
        f"- **True soft-voting bagging works:** Combining all {hp['n_estimators']} bootstrap models "
        f"yields **{_pct(bag['soft_vote_top1'])} Top-1** ({_pct(bag['soft_vote_top5'])} Top-5), "
        f"improving by **{gain_mean:+.2f}%** over the average individual bootstrap model, "
        f"**{gain_best:+.2f}%** over the single best bootstrap member, and "
        f"**{gain_base:+.2f}%** over the standalone Baseline CNN."
    )
    lines.append(
        f"- **Soft voting vs. hard voting:** Averaging softmax probabilities "
        f"({_pct(bag['soft_vote_top1'])}) preserves model confidence across 100 classes compared "
        f"to majority voting ({_pct(bag['hard_vote_top1'])})."
    )
    if hetero is not None:
        lines.append(
            f"- **Bagging strong learners vs. heterogeneous weak learners:** Even when properly "
            f"ensembled, the heterogeneous 5-architecture ensemble ({_pct(hetero['soft_vote_top1'])}) "
            f"shows how much base-learner capacity matters on 100-class classification."
        )

    return "\n".join(lines).strip() + "\n"


def update_readme(readme_path: Path, metrics_path: Path) -> None:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    readme_text = readme_path.read_text(encoding="utf-8")

    if START_MARKER not in readme_text or END_MARKER not in readme_text:
        raise ValueError(
            f"README {readme_path} must contain {START_MARKER} and {END_MARKER} markers."
        )

    before, rest = readme_text.split(START_MARKER, 1)
    _, after = rest.split(END_MARKER, 1)
    rendered = render_results_markdown(metrics)
    updated = f"{before}{START_MARKER}\n{rendered}{END_MARKER}{after}"
    readme_path.write_text(updated, encoding="utf-8")
    print(f"Updated {readme_path} from {metrics_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Update README.md results from metrics.json.")
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.json"))
    args = parser.parse_args()
    update_readme(args.readme, args.metrics)


if __name__ == "__main__":
    main()
