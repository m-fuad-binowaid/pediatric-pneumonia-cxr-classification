# Follow-Up Experiments (`08`–`10`)

These experiments run in an isolated folder (`experiments/`) so the shared `SPLIT_DATASET.zip` benchmark and core results (`01`–`07`) stay untouched. Each one investigates a specific practical question that came up after the main 5-model evaluation.

---

## Experiment A: Why `TTA` Collapsed & How Symmetric Training Fixed It (`08`–`09`)

### The Problem We Wanted to Test
In `01_Data_Prep_and_Split.ipynb`, the `BACTERIAL` class already had `1,932` real scans in `train/`, while `NORMAL` (`43%`) and `VIRUS` (`46%`) were padded with offline rotation, zoom, and shift transforms to match `1,932`. Meanwhile, `Validation (874)` and `Test (874)` were kept untouched and imbalanced.

Notebooks `08` and `09` tested two questions on **MobileNetV2**:
1. What happens if we artificially balance `Val` and `Test` with augmentation (`Exp 1A/1B`) instead of keeping real patient proportions?
2. What happens if we keep `Test (874)` completely real and apply **5-View Test-Time Augmentation (`TTA`)** — predicting each real scan across its original view plus 4 mildly shifted/zoomed views and averaging the probabilities (`Exp 2`)?

### What Actually Happened
- **Artificially balancing `Val/Test` gave misleadingly high accuracy (`84.54%` to `85.59%`):** Copying and augmenting easier `NORMAL` and `VIRUS` scans inflated the numbers by `+4.1%` without making the model any better on real scans.
- **Naive 5-View TTA crashed accuracy from `80.43%` down to `49.77%`:** Even though `Macro AUC` stayed high (`0.9116`), the model predicted **0 `BACTERIAL` scans** out of `874`. Why? Because during training, `MobileNetV2` only saw resampling borders and rotation blur on `NORMAL` and `VIRUS` — never on `BACTERIAL` — so it learned a shortcut: *"augmentation border artifact = NOT bacterial."* Giving real scans mild `TTA` transforms triggered that shortcut on every image.

### The Fix (`09_Experiment_Fair_Train_Aug_All3_and_TTA.ipynb`)
We removed all `aug_*.png` files from a copy of `train/`, oversampled `NORMAL` and `VIRUS` up to `1,932` with clean exact copies (removing the baked-in transform imbalance), and added a symmetric Keras `data_augmentation` layer (`+/- 9 deg` rotation, `+/- 8%` zoom, `+/- 4%` shift, reflect padding) so **all 3 classes received equal mild transforms during training**.

Result on untouched `Test (874)`: the shortcut vanished completely, and `5-View TTA (Weighted 2x)` improved over the baseline to **`81.12%` accuracy** (`0.8023` Macro F1, `0.9255` Macro AUC, and **`95.36%` `NORMAL` recall**).

| Condition | Test Set | Accuracy | Macro F1 | Macro AUC | `VIRUS` Recall | `Sick -> NORMAL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`05_MobileNetV2`)** | Real (`874`) | 80.43% | 0.7985 | 0.9227 | 64.13% | 9 / 637 |
| **Exp 1A: Saved Model -> Aug Test** | Synthetic (`1,242`) | 84.54% | 0.8454 | 0.9557 | 77.05% | 23 / 828 |
| **Exp 1B: Retrained w/ Aug Val -> Real Test** | Real (`874`) | 81.58% | 0.8087 | 0.9277 | 65.02% | 16 / 637 |
| **Exp 2B: Asymmetric Train -> 5-View TTA** | Real (`874`) | **49.77%** | 0.4724 | 0.9116 | 94.17% | 27 / 637 |
| **Exp 3: Symmetric All-3 Aug (Single View)** | Real (`874`) | 80.78% | 0.7974 | 0.9209 | 62.33% | 25 / 637 |
| **Exp 3 + 5-View TTA (Weighted 2x)** | Real (`874`) | **81.12%** | **0.8023** | **0.9255** | 62.78% | 19 / 637 |

<p align="center">
  <img src="results/mobilenet_aug_tta_comparison.png" width="48%" alt="Experiment 08 Results" />
  <img src="results/exp3_fair_aug_tta_comparison.png" width="48%" alt="Experiment 09 Fixed Fair Aug + TTA" />
</p>

---

## Experiment B: Can a 5-Model Ensemble Beat `ViT-B/16`? (`10`)

### Motivation & Setup
Pneumonia papers often report gains by combining multiple CNNs (Chouhan et al., 2020; Ayan et al., 2022; Hashmi et al., 2020; Kundu et al., 2021). [`10_Experiment_5Model_Ensemble_Voting.ipynb`](10_Experiment_5Model_Ensemble_Voting.ipynb) collects paired `Validation` and `Test` class probability arrays across all five architectures and tests 7 ensemble rules, using **only `Validation (874)`** to calculate model weights (`ensemble_weights.json`) so there is zero test leakage.

*Run note: Because `Random Forest`, `DenseNet121`, and `ViT-B/16` were trained fresh in Notebook `10` to export synchronized `.npz` probability files alongside cached `MobileNetV2` and `ResNet50+SVM` weights, single-model baselines here (`ViT 83.41%`, `DenseNet121 81.69%`, `SVM 81.46%`, `MobileNetV2 80.43%`, `RF 78.15%`) are compared cleanly within this same run.*

### Results on Locked `Test (874)`

| Model / Ensemble | 3-Class Acc | Binary Acc (`Norm vs Pneu`) | Macro F1 | Macro AUC | `VIRUS` F1 | `Sick -> NORMAL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ViT-B/16` (Single Best)** | **83.41%** | **96.80%** | **0.8194** | 0.9356 | 0.6667 | **8 / 637** |
| **Ens 7: Kundu `tanh` (Top-3: `ViT+DN+SVM`)** | 82.84% | 96.57% | 0.8170 | 0.9356 | **0.6716** | 12 / 637 |
| **Ens 3: Soft Voting Avg (5 Models)** | 82.84% | 96.57% | 0.8167 | **0.9359** | 0.6667 | 14 / 637 |
| **Ens 4: Acc-Weighted Soft (5 Models)** | 82.72% | 96.57% | 0.8157 | **0.9359** | 0.6651 | 14 / 637 |
| **Ens 5: Kundu `tanh` (5 Models)** | 82.72% | 96.57% | 0.8157 | **0.9359** | 0.6651 | 14 / 637 |
| **Ens 2: Weighted Majority (5 Models)** | 82.49% | 96.80% | 0.8137 | 0.9120 | 0.6602 | 13 / 637 |
| **Ens 1: Hard Majority (5 Models)** | 82.38% | 96.80% | 0.8123 | 0.8539 | 0.6569 | 12 / 637 |
| **`DenseNet121`** | 81.69% | 95.65% | 0.8034 | 0.9179 | 0.6520 | 20 / 637 |
| **`ResNet50 + SVM`** | 81.46% | 96.00% | 0.8069 | 0.9273 | 0.6667 | 15 / 637 |
| **`MobileNetV2`** | 80.43% | 96.68% | 0.7985 | 0.9227 | 0.6384 | 9 / 637 |
| **`Random Forest Hybrid`** | 78.15% | 94.28% | 0.7725 | 0.9092 | 0.6188 | 32 / 637 |

**Main Takeaway:** On binary detection (`Normal` vs `Pneumonia`), all ensembles match `~96.6%–96.8%` because every model agrees on obvious lung haziness. On the 3-class `BACTERIAL` vs. `VIRUS` distinction, averaging weaker CNNs/trees (`78.1%–81.7%`) slightly pulls down `ViT-B/16` (`83.41%` vs `82.84%`, `McNemar p = 0.5831`), though combining only the top three diverse models (**`ViT + DenseNet121 + SVM`** via Kundu `tanh` weighting) gets the highest `VIRUS` F1 (`0.6716`).

<p align="center">
  <img src="results/ensemble_comparison_chart.png" width="54%" alt="5-Model Ensemble Comparison" />
  <img src="results/ensemble_confusion_matrices.png" width="44%" alt="Ensemble vs ViT Confusion Matrices" />
</p>
