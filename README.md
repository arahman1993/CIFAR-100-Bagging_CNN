# CIFAR-100 Bagging CNN Ensemble

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arahman1993/CIFAR-100-Bagging_CNN/blob/main/notebooks/cifar100_bagging_cnn.ipynb)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An experimental study comparing a **Baseline Convolutional Neural Network (CNN)** against a **Bootstrap Aggregating (Bagging) CNN Ensemble** on the 100-class **CIFAR-100** image classification benchmark.

---

## Overview

Training deep CNNs on CIFAR-100 (`50,000` training / `10,000` test images, `32×32` RGB across `100` fine-grained classes) is prone to high variance and overfitting because each class has only 500 training images. This project evaluates how **Bagging (Bootstrap Aggregating)** affects generalization and compute cost:

1. Holding out a stratified **10% validation split** (`45,000` train / `5,000` val / `10,000` test) so validation curves, learning rate scheduling, and early stopping never touch the test set.
2. Training a **Baseline Single CNN** on the full training split.
3. Training **5 independent CNN estimators** on **bootstrap resamples** (sampling with replacement, tracking **Out-of-Bag (OOB)** accuracy on the ~36.8% unseen samples per estimator).
4. Combining ensemble predictions via **Soft Voting** (averaged softmax probabilities) and **Hard Voting** (majority class vote), and measuring how Top-1 / Top-5 accuracy scales from 1 to 5 estimators.
5. Optionally comparing against a **Heterogeneous 5-Architecture Ensemble** (`--include-heterogeneous`) that reproduces the 5 varied-capacity architectures from the original course experiment.

---

## Background & Evolution from the Course Project

This repository originally started as a 2021 course project notebook (preserved in git history at commit [`aa514f3`](https://github.com/arahman1993/CIFAR-100-Bagging_CNN/tree/aa514f3)). Reviewing the original notebook uncovered two methodological bugs that explained why "Bagging CNN" originally scored lower (`39.50%`) than the single baseline (`47.39%`):

- **Broken ensemble loop:** `members` was overwritten with a single model on every iteration, so predictions were never combined across models — the reported `39.50%` was simply the average of the 5 individual models' accuracies rather than an ensemble prediction.
- **No bootstrap sampling:** All 5 models trained on the identical full training set without resampling, and several models had very small capacity or severe overfitting without batch normalization or augmentation.

This refactored version fixes both bugs, modernizes the architecture and TensorFlow/Keras pipeline, and demonstrates genuine variance reduction from bagging on CIFAR-100 (raising single-model accuracy from `47.39%` → `65.75%` and soft-voting bagging accuracy to `67.88%` Top-1 / `90.61%` Top-5).

---

## Model Architecture

The shared base CNN ([`src/models.py`](src/models.py)) is a compact 3-block VGG-style architecture (`1,240,356` parameters):

- **On-the-fly Data Augmentation** (training only): `RandomFlip("horizontal")` + `RandomTranslation(0.1, 0.1)`
- **3 Convolutional Blocks** (`64 → 128 → 256` filters):
  - `Conv2D(3×3, padding="same")` → `BatchNormalization` → `ReLU`
  - `Conv2D(3×3, padding="same")` → `BatchNormalization` → `ReLU`
  - `MaxPooling2D(2×2)` → `Dropout(0.25)`
- **Classification Head**:
  - `GlobalAveragePooling2D` → `Dense(256)` → `BatchNormalization` → `ReLU` → `Dropout(0.45)` → `Dense(100, softmax)`
- **Optimization**: `Adam` (`lr=1e-3`) with `ReduceLROnPlateau` (`factor=0.5`, `min_lr=1e-5`), L2 weight decay (`1e-4`), and `EarlyStopping(patience=10, restore_best_weights=True)`.

---

## Results

<!-- RESULTS:START -->
**Run Configuration:** 50 max epochs · batch size `128` · Adam (`lr=0.001`) · 5 bootstrap estimators · augmentation=on · seed `42` (single run) · hardware: `Tesla T4` (TensorFlow `2.22.0`)

### Overall Model Comparison

| Model / Ensemble | Test Top-1 | Test Top-5 | Δ vs. Baseline Top-1 | Total Train Time |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline Single CNN** | 65.75% | 90.13% | — | 18m 51.1s |
| Bagging Members (Mean ± Std) | 61.93% ± 1.05% | — | -3.82% | 86m 9.9s |
| **Bagging CNN (Hard Vote)** | 67.66% | — | +1.91% | 86m 9.9s |
| **Bagging CNN (Soft Vote)** | **67.88%** | **90.61%** | **+2.13%** | 86m 9.9s |

### Individual Bagging Member Breakdown

| Member | Params | Epochs | Train Top-1* | Val Top-1 | OOB Top-1 | Test Top-1 | Test Top-5 | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bagging_cnn_1` | 1,240,356 | 48 | 79.78% | 61.48% | 62.81% | 62.36% | 87.48% | 17m 29.9s |
| `bagging_cnn_2` | 1,240,356 | 50 | 83.88% | 63.12% | 63.15% | 63.26% | 87.69% | 19m 11.1s |
| `bagging_cnn_3` | 1,240,356 | 34 | 70.60% | 59.72% | 60.71% | 60.13% | 86.64% | 13m 0.9s |
| `bagging_cnn_4` | 1,240,356 | 45 | 77.92% | 61.76% | 62.44% | 61.52% | 87.41% | 17m 1.3s |
| `bagging_cnn_5` | 1,240,356 | 49 | 80.96% | 62.66% | 62.97% | 62.38% | 87.90% | 19m 26.7s |

*\*`Train Top-1` in this run was logged from Keras epoch training accuracy (with dropout and data augmentation active). Subsequent runs of `src/ensemble.py` evaluate `Train Top-1` in inference mode on the restored weights.*

### Visual Analysis

![Accuracy Comparison](assets/accuracy_comparison.png)

![Ensemble Size Scaling](assets/ensemble_size_scaling.png)

![Baseline Learning Curves](assets/baseline_learning_curves.png)

![Bagging Learning Curves](assets/bagging_learning_curves.png)

### Key Takeaways

- **Bagging vs. single models:** Combining all 5 bootstrap models via soft voting reaches **67.88% Top-1** (90.61% Top-5), improving by **+5.95%** over the average individual bootstrap member (61.93%), improving by **+4.62%** over the single best bootstrap member (63.26%), and improving by **+2.13%** over the standalone Baseline CNN (65.75%).
- **Soft voting vs. hard voting:** Soft voting (67.88%) edges out hard majority voting (67.66%) by **+0.22%** by preserving class probability confidence across all 100 classes.
- **Ensemble size scaling (1 → 5 models):** Top-1 accuracy progressed `62.36% → 66.46% → 67.08% → 67.59% → 67.88%` as bootstrap estimators were added, at a total training cost of **~4.6×** the single baseline (86m 9.9s vs. 18m 51.1s).
- **Reproducibility note:** Metrics reflect a single base seed (`seed=42`) on a stratified 45k/5k/10k split; multi-seed runs can be used to measure baseline run-to-run variance.
<!-- RESULTS:END -->

---

## Project Structure

```text
CIFAR-100-Bagging_CNN/
├── README.md                          # Project overview, methodology, results & usage
├── requirements.txt                   # Python dependencies
├── LICENSE                            # MIT License
├── train.py                           # CLI entrypoint delegating to src/runner.py
├── src/
│   ├── __init__.py
│   ├── data.py                        # CIFAR-100 loading, stratified val split & bootstrap sampling
│   ├── models.py                      # Parameterized CNN builders & data augmentation
│   ├── ensemble.py                    # Bagging training, soft/hard voting, OOB & scaling metrics
│   ├── plots.py                       # Learning curves, accuracy comparison & scaling charts
│   └── runner.py                      # Shared experiment orchestration & artifact export
├── scripts/
│   └── update_readme.py               # Syncs results/metrics.json directly into README.md
├── notebooks/
│   └── cifar100_bagging_cnn.ipynb     # Clean Colab-ready showcase notebook
├── results/
│   └── metrics.json                   # Saved metrics from the full GPU benchmark run
└── assets/                            # Generated PNG plots embedded in README.md
```

---

## How to Run

### Option 1: Google Colab (Recommended — Free T4 GPU)

Click the **Open in Colab** badge at the top of this README, switch to **Runtime → Change runtime type → T4 GPU**, and select **Runtime → Run all**. The final cell zips `results/`, `assets/`, and `README.md` into `outputs.zip` and downloads it automatically.

### Option 2: Local Execution

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Quick 2-epoch CPU smoke test to verify the full pipeline
python train.py --smoke-test

# Full 50-epoch experiment (GPU strongly recommended; add --save-probs to export predictions.npz)
python train.py --epochs 50 --n-estimators 5
python scripts/update_readme.py
```

<details>
<summary>Optional: Headless Colab GPU Run via <code>google-colab-cli</code> (macOS / Linux)</summary>

```bash
uv tool install google-colab-cli
colab new -s cifar100 --gpu T4
colab ssh -s cifar100 -- "git clone https://github.com/arahman1993/CIFAR-100-Bagging_CNN.git && cd CIFAR-100-Bagging_CNN && python train.py --epochs 50 --n-estimators 5 && zip -r outputs.zip results/ assets/"
colab download -s cifar100 /content/CIFAR-100-Bagging_CNN/outputs.zip ./outputs.zip
colab stop -s cifar100

unzip -o outputs.zip && rm outputs.zip
python scripts/update_readme.py
```

</details>
