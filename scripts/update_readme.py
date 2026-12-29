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


def _describe_delta(delta_pct_pts: float) -> str:
    if delta_pct_pts > 0.05:
        return f"improving by **+{delta_pct_pts:.2f}%**"
    if delta_pct_pts < -0.05:
        return f"trailing by **{delta_pct_pts:.2f}%**"
    return f"matching within **{delta_pct_pts:+.2f}%**"


def render_results_markdown(metrics: dict) -> str:
    hp = metrics["hyperparameters"]
    hw = metrics["hardware"]
    base = metrics["baseline"]
    bag = metrics["bagging"]
    hetero = metrics.get("heterogeneous")
    is_smoke = bool(metrics.get("is_smoke_test"))
    train_eval_mode = metrics.get("train_eval_mode", "training")

    lines: list[str] = []
    if is_smoke:
        lines.append(
            "> **Note:** The numbers below are from a quick `--smoke-test` run. "
            "Run `python train.py --epochs 50 --n-estimators 5` on a GPU "
            "(e.g., Google Colab T4) and re-run `python scripts/update_readme.py` "
            "to populate full benchmark results.\n"
        )

    lines.append(
        f"**Run Configuration:** {hp['epochs']} max epochs · batch size `{hp['batch_size']}` · "
        f"Adam (`lr={hp['learning_rate']}`) · {hp['n_estimators']} bootstrap estimators · "
        f"augmentation={'on' if hp['use_augmentation'] else 'off'} · seed `{hp['seed']}` (single run) · "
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

    train_col = "Train Top-1" if train_eval_mode == "inference" else "Train Top-1*"
    lines.append("\n### Individual Bagging Member Breakdown\n")
    lines.append(
        f"| Member | Params | Epochs | {train_col} | Val Top-1 | OOB Top-1 | Test Top-1 | Test Top-5 | Time |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in bag["members"]:
        lines.append(
            f"| `{m['name']}` | {m['params']:,} | {m['epochs_ran']} | "
            f"{_pct(m['train_top1'])} | {_pct(m['val_top1'])} | {_pct(m.get('oob_top1'))} | "
            f"{_pct(m['test_top1'])} | {_pct(m['test_top5'])} | {_fmt_time(m['train_time_sec'])} |"
        )

    if train_eval_mode != "inference":
        lines.append(
            "\n*\\*`Train Top-1` in this run was logged from Keras epoch training accuracy "
            "(with dropout and data augmentation active). Subsequent runs of `src/ensemble.py` "
            "evaluate `Train Top-1` in inference mode on the restored weights.*"
        )

    if hetero is not None:
        lines.append("\n### Individual Heterogeneous Ensemble Member Breakdown\n")
        lines.append(
            f"| Member | Params | Epochs | {train_col} | Val Top-1 | Test Top-1 | Test Top-5 | Time |"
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

    if not is_smoke:
        gain_base = (bag["soft_vote_top1"] - base_top1) * 100
        gain_best = bag["ensemble_gain_over_best"] * 100
        gain_mean = bag["ensemble_gain_over_mean"] * 100
        soft_vs_hard = (bag["soft_vote_top1"] - bag["hard_vote_top1"]) * 100
        compute_ratio = (
            bag["total_train_time_sec"] / base["train_time_sec"]
            if base["train_time_sec"] > 0
            else float(hp["n_estimators"])
        )

        lines.append("### Key Takeaways\n")
        lines.append(
            f"- **Bagging vs. single models:** Combining all {hp['n_estimators']} bootstrap models "
            f"via soft voting reaches **{_pct(bag['soft_vote_top1'])} Top-1** "
            f"({_pct(bag['soft_vote_top5'])} Top-5), {_describe_delta(gain_mean)} over the average "
            f"individual bootstrap member ({_pct(bag['individual_mean_top1'])}), "
            f"{_describe_delta(gain_best)} over the single best bootstrap member "
            f"({_pct(bag['best_member_top1'])}), and {_describe_delta(gain_base)} over the "
            f"standalone Baseline CNN ({_pct(base_top1)})."
        )

        if soft_vs_hard > 0.05:
            vote_cmp = (
                f"Soft voting ({_pct(bag['soft_vote_top1'])}) edges out hard majority voting "
                f"({_pct(bag['hard_vote_top1'])}) by **+{soft_vs_hard:.2f}%** by preserving class "
                f"probability confidence across all 100 classes."
            )
        elif soft_vs_hard < -0.05:
            vote_cmp = (
                f"Hard majority voting ({_pct(bag['hard_vote_top1'])}) outperformed soft voting "
                f"({_pct(bag['soft_vote_top1'])}) by **{-soft_vs_hard:.2f}%** on this run."
            )
        else:
            vote_cmp = (
                f"Soft voting ({_pct(bag['soft_vote_top1'])}) and hard majority voting "
                f"({_pct(bag['hard_vote_top1'])}) performed nearly identically ({soft_vs_hard:+.2f}%)."
            )
        lines.append(f"- **Soft voting vs. hard voting:** {vote_cmp}")

        scaling_str = " → ".join(f"{v * 100:.2f}%" for v in bag["scaling_top1"])
        lines.append(
            f"- **Ensemble size scaling (1 → {len(bag['scaling_top1'])} models):** "
            f"Top-1 accuracy progressed `{scaling_str}` as bootstrap estimators were added, "
            f"at a total training cost of **~{compute_ratio:.1f}×** the single baseline "
            f"({_fmt_time(bag['total_train_time_sec'])} vs. {_fmt_time(base['train_time_sec'])})."
        )

        if hetero is not None:
            h_vs_bag = (hetero["soft_vote_top1"] - bag["soft_vote_top1"]) * 100
            lines.append(
                f"- **Heterogeneous vs. homogeneous bagging:** The heterogeneous 5-architecture "
                f"ensemble reached **{_pct(hetero['soft_vote_top1'])} Top-1** "
                f"({_pct(hetero['soft_vote_top5'])} Top-5), {_describe_delta(h_vs_bag)} compared "
                f"to the homogeneous Bagging CNN."
            )

        lines.append(
            f"- **Reproducibility note:** Metrics reflect a single base seed (`seed={hp['seed']}`) "
            f"on a stratified 45k/5k/10k split; multi-seed runs can be used to measure baseline "
            f"run-to-run variance."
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
