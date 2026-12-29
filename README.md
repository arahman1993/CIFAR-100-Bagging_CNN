# CIFAR-100 Bagging CNN Ensemble

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arahman1993/CIFAR-100-Bagging_CNN/blob/main/notebooks/cifar100_bagging_cnn.ipynb)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An experimental study comparing a **Baseline Convolutional Neural Network (CNN)** against a **Bootstrap Aggregating (Bagging) CNN Ensemble** — and a **Heterogeneous 5-Architecture CNN Ensemble** — on the 100-class **CIFAR-100** image classification benchmark.

---

## Overview

Training deep CNNs on CIFAR-100 (`50,000` training / `10,000` test images, `32×32` RGB across `100` fine-grained classes) is prone to high variance and overfitting because each class has only 500 training images. This project evaluates how **Bagging (Bootstrap Aggregating)** improves generalization by:

1. Holding out a stratified **10% validation split** (`45,000` train / `5,000` val / `10,000` test) so validation curves and early stopping never touch the test set.
2. Training a **Baseline Single CNN** on the full training split.
3. Training **5 independent CNN estimators** on **bootstrap resamples** (sampling with replacement, tracking **Out-of-Bag (OOB)** accuracy on the ~36.8% unseen samples per estimator).
4. Combining ensemble predictions via **Soft Voting** (averaged softmax probabilities) and **Hard Voting** (majority class vote), and measuring how Top-1 / Top-5 accuracy scales from 1 to 5 estimators.
5. Optionally comparing against a **Heterogeneous 5-Architecture Ensemble** (modernized versions of the 5 varied-capacity CNNs from the original course experiment) to illustrate why bagging strong base learners outperforms mixing underfitting weak learners.

---

## Model Architecture

The shared base CNN (`src/models.py`) is a compact 3-block VGG-style architecture (~1.2M parameters):

- **On-the-fly Data Augmentation** (training only): `RandomFlip("horizontal")` + `RandomTranslation(0.1, 0.1)`
- **3 Convolutional Blocks** (`64 → 128 → 256` filters):
  - `Conv2D(3×3, padding="same")` → `BatchNormalization` → `ReLU`
  - `Conv2D(3×3, padding="same")` → `BatchNormalization` → `ReLU`
  - `MaxPooling2D(2×2)` → `Dropout(0.25)`
- **Classification Head**:
  - `GlobalAveragePooling2D` → `Dense(256)` → `BatchNormalization` → `ReLU` → `Dropout(0.45)` → `Dense(100, softmax)`
- **Optimization**: `Adam` (`lr=1e-3`) with `ReduceLROnPlateau` (`factor=0.5`, `min_lr=1e-5`), L2 weight decay (`1e-4`), and `EarlyStopping(restore_best_weights=True)`.

---

## Results

<!-- RESULTS:START -->
> **Pending full GPU run:** Run `python train.py --epochs 50 --n-estimators 5 --include-heterogeneous` on a GPU (e.g., Google Colab T4) and run `python scripts/update_readme.py` to populate this section with verified results and plots.
<!-- RESULTS:END -->

---

## Project Structure

```text
CIFAR-100-Bagging_CNN/
├── README.md                          # Project overview, methodology, results & usage
├── requirements.txt                   # Python dependencies
├── LICENSE                            # MIT License
├── train.py                           # End-to-end CLI runner for training, eval & plotting
├── src/
│   ├── __init__.py
│   ├── data.py                        # CIFAR-100 loading, stratified val split & bootstrap sampling
│   ├── models.py                      # Parameterized CNN builders & data augmentation
│   ├── ensemble.py                    # Bagging training, soft/hard voting, OOB & scaling metrics
│   └── plots.py                       # Learning curves, accuracy comparison & scaling charts
├── scripts/
│   └── update_readme.py               # Syncs results/metrics.json directly into README.md
├── notebooks/
│   └── cifar100_bagging_cnn.ipynb     # Clean Colab-ready showcase notebook
├── results/                           # Saved metrics.json from training runs
└── assets/                            # Generated PNG plots embedded in README.md
```

---

## How to Run

### Option 1: Google Colab via Antigravity Plugin (macOS / Linux — Recommended)

Install the official [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) and Antigravity plugin once on your Mac:

```bash
uv tool install google-colab-cli
agy plugin install https://github.com/googlecolab/google-colab-cli
```

Then ask the **Antigravity App** on your Mac to run the experiment on a Colab T4 GPU (or run the commands directly):

```bash
colab new -s cifar100 --gpu T4
colab ssh -s cifar100 -- "git clone https://github.com/arahman1993/CIFAR-100-Bagging_CNN.git && cd CIFAR-100-Bagging_CNN && python train.py --epochs 50 --n-estimators 5 --include-heterogeneous && zip -r outputs.zip results/ assets/"
colab download -s cifar100 /content/CIFAR-100-Bagging_CNN/outputs.zip ./outputs.zip
colab stop -s cifar100

# Extract results + plots and automatically sync README.md
unzip -o outputs.zip && rm outputs.zip
python scripts/update_readme.py
```

### Option 2: Click "Open in Colab"

Click the **Open in Colab** badge at the top of this README, switch to **Runtime → Change runtime type → T4 GPU**, and select **Runtime → Run all**.

### Option 3: Local Execution

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Quick 2-epoch CPU smoke test to verify the full pipeline
python train.py --smoke-test --include-heterogeneous

# Full 50-epoch experiment (GPU strongly recommended)
python train.py --epochs 50 --n-estimators 5 --include-heterogeneous
python scripts/update_readme.py
```
