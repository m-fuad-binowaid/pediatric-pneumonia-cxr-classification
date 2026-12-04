# Pediatric Chest X-Ray Pneumonia Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow & Keras](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.17%2B-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

This project classifies pediatric chest X-ray images into three classes — **Normal**, **Bacterial Pneumonia**, and **Viral Pneumonia** — using five different machine learning and deep learning models (`ViT-B/16`, `DenseNet121`, `ResNet50 + SVM`, `MobileNetV2`, and `Hybrid CNN + Random Forest`), plus visual explanations (`Grad-CAM`) and follow-up experiments on augmentation bias and ensembling.

![Test-Set Performance Comparison](assets/figures/evaluation/overall_comparison_bar.png)

---

## Introduction & Problem Statement

Pneumonia is one of the most serious lung infections in young children, and a chest X-ray is usually the first scan doctors use to check for it. However, reading pediatric X-rays accurately is difficult in practice:

1. **Bacterial vs. Viral pneumonia looks very similar on X-rays:** Even experienced clinicians can struggle to tell them apart visually, yet treatment depends on the cause (bacterial cases need antibiotics, while viral cases usually need supportive care).
2. **Missing a sick child is dangerous:** Falsely labeling an infected X-ray as `NORMAL` delays care, so tracking **clinical miss rate (`Pneumonia -> NORMAL`)** matters just as much as overall accuracy.
3. **Public datasets have data-quality traps:** The widely used Kermany et al. (2018) chest X-ray dataset (`5,856` scans) has heavy class imbalance (`47.5%` bacterial vs. `25.5%` viral), exact duplicate files, inconsistent brightness/contrast, and a default validation folder with only **16 images**.

**Goal:** Build a clean, zero-leakage benchmark across classic ML, CNN transfer learning, and Vision Transformers on identical splits — and check not only how accurate each model is, but *why* it makes mistakes and what regions of the lung it actually looks at.

---

## Project Workflow

```mermaid
flowchart LR
    A["Raw Chest X-Rays\n(5,856 Scans)"] --> B["00: Data Audit & EDA\nPixel Stats + SHA-256 Check"]
    B --> C["01: Clean Split\n32 Duplicates Removed -> 5,824\n70% Train / 15% Val / 15% Test"]
    C --> D["Train Split\n5,796 after balance"]
    C --> E["Real Val (874) & Test (874)\n100% Untouched"]
    D --> M1["02: Custom CNN + RF"]
    D --> M2["03: ResNet50 + SVM"]
    D --> M3["04: DenseNet121"]
    D --> M4["05: MobileNetV2 + Grad-CAM"]
    D --> M5["06: ViT-B/16"]
    M1 & M2 & M3 & M4 & M5 --> EV["07: Model Comparison\nConfidence Intervals & Miss Rates"]
    EV --> EX["08-10: Extra Experiments\nTTA Bias Fix & 5-Model Ensembles"]
```

1. **Exploratory Analysis (`00`):** Resize scans to `224x224` grayscale, measure basic brightness, contrast, and texture stats, and run `SHA-256` hashing to catch duplicate files.
2. **Leakage-Free Dataset Prep (`01`):** Remove the `32` exact duplicates before splitting, build a balanced `Train` split while keeping `Val` (`874`) and `Test` (`874`) 100% original, and verify `0` overlapping hashes across splits.
3. **Model Progression (`02`–`06`):** Test five distinct approaches from simple custom convolutions + Random Forest up to ImageNet-pretrained CNNs and a Vision Transformer (`ViT-B/16`).
4. **Evaluation & Explainability (`05`, `07`):** Compare models on the exact same `874` test images using Macro F1, 95% Wilson confidence intervals, per-class confusion matrices, `Grad-CAM` lung heatmaps, and `2D PCA` feature plots.
5. **Follow-Up Experiments (`08`–`10`):** Test why `5-View TTA` initially broke on `MobileNetV2` (`80.4% -> 49.8%`), fix the training augmentation bug (`81.1%`), and test 7 ensemble voting methods across all 5 models.

---

## Dataset Setup & Early Findings

Before training any model, [`00_Exploratory_Data_Analysis.ipynb`](notebooks/00_Exploratory_Data_Analysis.ipynb) checked whether simple pixel statistics could separate the three classes:

- **Brightness alone is not enough:** Mean image intensity sits almost in the same place across all three classes (`0.4809` Normal, `0.4768` Bacterial, `0.4910` Viral), and mean/median brightness are `96.7%` correlated (`r = 0.9674`).
- **Contrast and texture give weak hints:** Normal lungs show slightly higher median contrast (`0.2392`) and local texture (`0.0191`) than Bacterial (`0.2052`, `0.0139`), though distributions overlap heavily. Trained on these 4 numbers alone, Random Forest only reached **`61.10%`** test accuracy.
- **Fixing Kaggle's split (`01`):** Because Kaggle's original `val/` folder only had `16` images and raw folders shared `32` exact duplicates, we deduplicated down to `5,824` unique images and built a stratified `70 / 15 / 15` split (`4,076` Train / `874` Val / `874` Test). Only the `Train` set was balanced to `1,932` per class (`5,796` total), leaving `Val` and `Test` untouched. Full stats are in [`data/README.md`](data/README.md) and [`docs/EDA_AND_METHODOLOGY.md`](docs/EDA_AND_METHODOLOGY.md).

<p align="center">
  <img src="assets/figures/eda/01_class_distribution.png" width="38%" alt="Raw Class Distribution" />
  <img src="assets/figures/data_prep/split_balance_chart.png" width="58%" alt="Stratified Split Before and After Augmentation" />
</p>

---

## Model Benchmark Results (`874` Real Test Scans)

All five models were trained on the same `Train (5,796)` images, tuned only on `Val (874)`, and tested once on the locked `Test (874)` split (`237` Normal, `414` Bacterial, `223` Viral). Full CSV tables are in [`results/`](results/model_comparison_metrics.csv).

| Rank | Model | Approach | Test Acc | 95% Wilson CI | Macro F1 | Macro AUC | `VIRUS` F1 | Missed Pneumonia (`-> NORMAL`) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | [**ViT-B/16**](notebooks/06_ViT_Vision_Transformer.ipynb) | Vision Transformer (`ImageNet-21k`) | **82.72%** | `[80.1%, 85.1%]` | **0.8163** | **0.9341** | 0.6569 | **5 / 637 (0.78%)** |
| **2** | [**DenseNet121**](notebooks/04_DenseNet121.ipynb) | Two-stage fine-tuned CNN | 81.58% | `[78.9%, 84.0%]` | 0.8067 | - | **0.6667** | 19 / 637 (2.98%) |
| **3** | [**ResNet50 + SVM**](notebooks/03_SVM.ipynb) | Frozen `ResNet50` + Stats + RBF `SVC` | 81.35% | `[78.6%, 83.8%]` | 0.8053 | 0.9273 | 0.6620 | 17 / 637 (2.67%) |
| **4** | [**MobileNetV2**](notebooks/05_MobileNetV2.ipynb) | Lightweight fine-tuned CNN + `Grad-CAM` | 80.43% | `[77.7%, 82.9%]` | 0.7985 | 0.9227 | 0.6384 | **9 / 637 (1.41%)** |
| **5** | [**CNN + Random Forest**](notebooks/02_Random_Forest.ipynb) | 4-Block custom CNN (`64`) + Stats (`4`) | 78.83% | `[76.0%, 81.4%]` | 0.7812 | - | 0.6327 | 21 / 637 (3.30%) |

*Note: Macro OvR ROC-AUC is shown for the three models (`03`, `05`, `06`) that saved continuous probability vectors on the main run. All-5-model ROC-AUCs (`0.9092` to `0.9356`) are also recorded in [`experiments/10`](experiments/10_Experiment_5Model_Ensemble_Voting.ipynb).*

### What We Learned From the Five Models

- **`ViT-B/16` (`82.72%`) gave the best overall accuracy and safety:** Splitting the scan into `16x16` patches with self-attention lets the model see patterns across both lungs at once, cutting missed pneumonia cases (`Pneumonia -> NORMAL`) down to just **`5 / 637` (`0.78%`)**.
- **`DenseNet121` (`81.58%`) and `ResNet50 + SVM` (`81.35%`) stayed right behind:** Unfreezing `DenseNet121`'s last dense block (`conv5_block1+`) lifted viral detection to the highest `VIRUS` F1 (`0.6667`), while `ResNet50 + SVM` proved that strong pretrained features with `StandardScaler` and 5-fold `GridSearchCV` can beat heavy training without fine-tuning the backbone.
- **`MobileNetV2` (`80.43%`) is the best lightweight option:** With only `~2.2M` backbone parameters, it kept bacterial misses to **`1 / 414`** (`NORMAL` precision `0.9602`) and produced clean, localized `Grad-CAM` lung heatmaps.
- **From-scratch CNNs fall short of transfer learning (`78.83%`):** Adding `64` custom CNN features boosted Random Forest dramatically from `61.10%` to `78.83%`, but shallow convolutions trained from zero still lagged behind ImageNet-pretrained models.
- **Every model hit the same clinical bottleneck:** Across all five architectures, `75%` to `85%` of total mistakes happened between `BACTERIAL` and `VIRUS` (`128 / 151` errors in `ViT-B/16`), while separating healthy vs. sick scans was already `92%–95%` F1.

![All 5 Confusion Matrices](assets/figures/evaluation/confusion_matrices.png)

<p align="center">
  <img src="assets/figures/evaluation/accuracy_confidence_intervals.png" width="49%" alt="95% Wilson Confidence Intervals" />
  <img src="assets/figures/evaluation/per_class_heatmap.png" width="49%" alt="Per-Class Metric Heatmap" />
</p>

---

## Model Interpretability (`Grad-CAM` & `2D PCA`)

High accuracy means little in medical AI if a model cheats by reading corner text (`R`/`L` stamps) or scan borders. To check this:

- **Inside `MobileNetV2` ([`05_MobileNetV2.ipynb`](notebooks/05_MobileNetV2.ipynb)):** `Grad-CAM` overlays and internal feature maps (`112x112` ribs -> `28x28` lung haze -> `7x7` disease hotspots) confirm the network focuses inside the lung fields on focal bacterial consolidations and bilateral viral haziness.
- **Inside `ResNet50 + SVM` ([`03_SVM.ipynb`](notebooks/03_SVM.ipynb)):** Projecting the `2,052` features into `2D PCA` visually shows why `NORMAL` separates cleanly (`836` support vectors) while `BACTERIAL` (`1,487` SVs) and `VIRUS` (`1,406` SVs) overlap along the decision boundary.

<p align="center">
  <img src="assets/figures/models/05_mobilenet_gradcam_xai.png" width="60%" alt="MobileNetV2 Grad-CAM Heatmaps" />
  <img src="assets/figures/models/03_svm_pca_2d_decision_regions.png" width="38%" alt="SVM 2D PCA Decision Regions" />
</p>

---

## Follow-Up Experiments ([`experiments/`](experiments/README.md))

After completing the main benchmark, two isolated studies checked important failure modes:

1. **The Augmentation Shortcut Bug (`08` & `09`):**
   - When we first ran `5-View TTA` (predicting on 5 mildly shifted/zoomed copies of each real test image) on `MobileNetV2`, accuracy unexpectedly collapsed from **`80.43%` down to `49.77%`**, predicting **0 `BACTERIAL` cases**.
   - **Why it broke:** Because `BACTERIAL` already had `1,932` raw scans in `01_Data_Prep`, only `NORMAL` (`43%`) and `VIRUS` (`46%`) had been augmented offline. `MobileNetV2` quietly learned a shortcut (*"slight zoom/border artifact = not bacterial"*). Meanwhile, inflating `Test` with synthetic copies falsely raised accuracy to `84.54%`.
   - **How we fixed it (`09`):** Stripping out offline augs and applying symmetric on-the-fly Keras augmentation equally to **all 3 training classes** killed the shortcut and brought `5-View TTA` on untouched real scans up to **`81.12%` accuracy** (`0.8023` Macro F1, `0.9255` Macro AUC, `95.36%` Normal recall).
2. **Do 5-Model Ensembles Beat `ViT-B/16`? (`10`):**
   - We tested 7 voting schemes — Hard/Weighted Majority (Chouhan et al., 2020), Soft Probability Averaging (Ayan et al., 2022), Accuracy-Weighted Soft Voting (Hashmi et al., 2020), and `tanh` multi-metric weighting (Kundu et al., 2021) — using validation-only weights.
   - None beat standalone `ViT-B/16` in accuracy (`83.41%` vs `82.84%`, McNemar `p = 0.5831`) because combining weaker CNN/tree votes slightly diluted `ViT`'s predictions on borderline viral/bacterial scans, though **Top-3 Kundu fusion (`ViT + DenseNet121 + SVM`)** achieved the best `VIRUS` F1 (`0.6716`).

Full tables and plots are in [`experiments/README.md`](experiments/README.md).

---

## Notebooks

| # | Notebook | Description | Colab |
| :---: | :--- | :--- | :---: |
| `00` | [`00_Exploratory_Data_Analysis.ipynb`](notebooks/00_Exploratory_Data_Analysis.ipynb) | Raw dataset stats, 4 pixel features & `SHA-256` duplicate check | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-fuad-binowaid/pediatric-pneumonia-cxr-classification/blob/main/notebooks/00_Exploratory_Data_Analysis.ipynb) |
| `01` | [`01_Data_Prep_and_Split.ipynb`](notebooks/01_Data_Prep_and_Split.ipynb) | Deduplication, `70/15/15` split & Train class balancing | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-fuad-binowaid/pediatric-pneumonia-cxr-classification/blob/main/notebooks/01_Data_Prep_and_Split.ipynb) |
| `02` | [`02_Random_Forest.ipynb`](notebooks/02_Random_Forest.ipynb) | Custom 4-block CNN (`64`) + stats (`4`) + tuned Random Forest | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-fuad-binowaid/pediatric-pneumonia-cxr-classification/blob/main/notebooks/02_Random_Forest.ipynb) |
| `03` | [`03_SVM.ipynb`](notebooks/03_SVM.ipynb) | Frozen `ResNet50` + stats + 5-fold RBF `SVM` + `2D PCA` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-fuad-binowaid/pediatric-pneumonia-cxr-classification/blob/main/notebooks/03_SVM.ipynb) |
| `04` | [`04_DenseNet121.ipynb`](notebooks/04_DenseNet121.ipynb) | Two-stage fine-tuning (`conv5_block1` onward) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-fuad-binowaid/pediatric-pneumonia-cxr-classification/blob/main/notebooks/04_DenseNet121.ipynb) |
| `05` | [`05_MobileNetV2.ipynb`](notebooks/05_MobileNetV2.ipynb) | Lightweight `MobileNetV2` + `Grad-CAM` + internal feature maps | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-fuad-binowaid/pediatric-pneumonia-cxr-classification/blob/main/notebooks/05_MobileNetV2.ipynb) |
| `06` | [`06_ViT_Vision_Transformer.ipynb`](notebooks/06_ViT_Vision_Transformer.ipynb) | `ViT-B/16` (`keras_hub` ImageNet-21k) warmup + fine-tune | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-fuad-binowaid/pediatric-pneumonia-cxr-classification/blob/main/notebooks/06_ViT_Vision_Transformer.ipynb) |
| `07` | [`07_Evaluation_and_Comparison.ipynb`](notebooks/07_Evaluation_and_Comparison.ipynb) | Unified metrics, `95%` Wilson CIs & clinical error audit | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-fuad-binowaid/pediatric-pneumonia-cxr-classification/blob/main/notebooks/07_Evaluation_and_Comparison.ipynb) |
| `08` | [`08_Experiment_Val_Test_Aug_and_TTA.ipynb`](experiments/08_Experiment_Val_Test_Aug_and_TTA.ipynb) | Testing `Val/Test` augmentation vs `5-View TTA` collapse | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-fuad-binowaid/pediatric-pneumonia-cxr-classification/blob/main/experiments/08_Experiment_Val_Test_Aug_and_TTA.ipynb) |
| `09` | [`09_Experiment_Fair_Train_Aug_All3_and_TTA.ipynb`](experiments/09_Experiment_Fair_Train_Aug_All3_and_TTA.ipynb) | Fixing the augmentation shortcut with symmetric training | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-fuad-binowaid/pediatric-pneumonia-cxr-classification/blob/main/experiments/09_Experiment_Fair_Train_Aug_All3_and_TTA.ipynb) |
| `10` | [`10_Experiment_5Model_Ensemble_Voting.ipynb`](experiments/10_Experiment_5Model_Ensemble_Voting.ipynb) | Benchmarking 7 voting ensembles across all 5 models | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-fuad-binowaid/pediatric-pneumonia-cxr-classification/blob/main/experiments/10_Experiment_5Model_Ensemble_Voting.ipynb) |

---

## How to Run

Raw image zips (`~180 MB+`) and trained weights (up to `1 GB`) are excluded via [`.gitignore`](.gitignore). The notebooks were run on Google Colab (`T4` GPU) using Google Drive storage. To run locally:

```bash
git clone https://github.com/m-fuad-binowaid/pediatric-pneumonia-cxr-classification.git
cd pediatric-pneumonia-cxr-classification
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then update the Drive paths in Cell 1 to local folders and follow [`data/README.md`](data/README.md) to download the dataset via `kagglehub`.

---

## Repository Structure

```text
pediatric-pneumonia-cxr-classification/
├── notebooks/       # 00–07: EDA, split setup, 5 model pipelines, unified comparison
├── experiments/     # 08–10: TTA shortcut debugging & 5-model ensemble voting
├── results/         # Benchmark CSVs (metrics, composite ranks, clinical error audit)
├── data/            # Dataset notes & split_summary.csv
├── docs/            # EDA statistics & model setup summary
├── assets/figures/  # Figures exported from the notebooks
└── requirements.txt
```

---

## References

- Kermany, D. S., et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5), 1122-1131.e9.
- Masud, M., et al. (2021). A pneumonia diagnosis scheme based on hybrid features extracted from chest radiographs using an ensemble learning algorithm. *Journal of Healthcare Engineering*, 2021, 8862089.
- Avola, D., et al. (2022). Study on transfer learning capabilities for pneumonia classification in chest-X-rays images. *Computer Methods and Programs in Biomedicine*, 221, 106833.
- Kundu, R., et al. (2021). Pneumonia detection in chest X-ray images using an ensemble of deep learning models. *PLoS ONE*, 16(9), e0256630.
- Ayan, E., Karabulut, B., & Ünver, H. M. (2022). Diagnosis of pediatric pneumonia with ensemble of deep convolutional neural networks in chest X-ray images. *Arabian Journal for Science and Engineering*, 47, 2123-2139.
- Chouhan, V., et al. (2020). A novel transfer learning based approach for pneumonia detection in chest X-ray images. *Applied Sciences*, 10(2), 559.
- Hashmi, M. F., et al. (2020). Efficient pneumonia detection in chest xray images using deep transfer learning. *Diagnostics*, 10(6), 417.
- Meedeniya, D., et al. (2022). Chest X-ray analysis empowered with deep learning: A systematic review. *Applied Soft Computing*, 126, 109319.
- Ha, P. N., Doucet, A., & Tran, G. S. (2023). Vision Transformer for Pneumonia Classification in X-ray Images. *ICIIT 2023*, 185-192.
- Rickard, D., Kabir, M. A., & Homaira, N. (2025). Machine learning-based approaches for distinguishing viral and bacterial pneumonia in paediatrics: A scoping review. *Computer Methods and Programs in Biomedicine*, 268, 108802.
- DeGrave, A. J., Janizek, J. D., & Lee, S.-I. (2021). AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*, 3, 610-619.

## Contributors

- **Mohammed Bin Owaid** ([@m-fuad-binowaid](https://github.com/m-fuad-binowaid))
- **Chan Ken Ji**
- **Lee Shun Yap**
