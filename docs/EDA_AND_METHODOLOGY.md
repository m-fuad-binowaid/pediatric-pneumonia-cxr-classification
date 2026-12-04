# Exploratory Data Analysis & Modeling Notes

Before training deep neural networks, [`00_Exploratory_Data_Analysis.ipynb`](../notebooks/00_Exploratory_Data_Analysis.ipynb) audited all `5,856` scans in the dataset to understand image quality, class balance, and whether simple visual statistics can distinguish bacterial from viral pneumonia.

---

## 1. Raw Dataset Audit (`5,856` Scans)

Every image was converted to `224 x 224` grayscale on a `[0, 1]` intensity scale. All `5,856` files loaded cleanly (`0` corrupted images), and `SHA-256` hashing caught `32` exact duplicate files (`5,824` unique scans).

| Category | Image Count | Percentage (%) | Visual Notes |
| :--- | :---: | :---: | :--- |
| **`NORMAL`** | 1,583 | 27.03% | Clear lung fields; higher contrast and edge detail |
| **`BACTERIAL`** | 2,780 | 47.47% | Largest class (`~47.5%`); denser, often focal opacities |
| **`VIRUS`** | 1,493 | 25.50% | Smallest class (`~25.5%`); diffuse interstitial patterns |
| **Total** | **5,856** | **100.00%** | Contains **32 exact `SHA-256` duplicates** |

![Class Distribution](../assets/figures/eda/01_class_distribution.png)

---

## 2. Handcrafted Image Features & Statistical Findings

To describe the scans numerically before deep learning, we computed four simple descriptors per image:
- **`mean_intensity`:** Average normalized pixel brightness (`0` = black, `1` = white).
- **`median_intensity`:** Middle brightness value across pixels.
- **`contrast`:** Standard deviation of pixel values (how spread out light and dark regions are).
- **`texture`:** Mean absolute difference between neighboring pixels (captures fine local detail vs. smooth haze).

### Summary Statistics (`5,856` Scans)

| Feature | Mean | Median | Std Dev | Min | Max | Skewness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mean_intensity`** | 0.4815 | 0.4814 | 0.0721 | 0.2303 | 0.8688 | -0.0281 |
| **`median_intensity`** | 0.5211 | 0.5255 | 0.0917 | 0.2196 | 0.8902 | -0.2640 |
| **`contrast`** | 0.2217 | 0.2230 | 0.0367 | 0.0774 | 0.3421 | -0.2297 |
| **`texture`** | 0.0160 | 0.0156 | 0.0035 | 0.0054 | 0.0281 | +0.2750 |

### What These Statistics Showed
- **Brightness does not separate the three classes:** Average pixel brightness sits very close across groups (`0.4809` `NORMAL`, `0.4768` `BACTERIAL`, `0.4910` `VIRUS`), and mean and median brightness move almost together (`r = 0.9674`).
- **Normal scans have higher contrast and texture, with heavy overlap:** `NORMAL` images hold higher median contrast (`0.2392`) and texture (`0.0191`) than `BACTERIAL` (`0.2052`, `0.0139`) and `VIRUS` (`0.2342`, `0.0151`), while contrast and texture correlate moderately (`r = 0.4940`). Brightness correlates weakly or near zero with contrast (`r = 0.2052` median, `0.0760` mean) and texture (`r = -0.0577` median, `-0.0434` mean).
- **Handcrafted stats alone hit a low ceiling:** When we fed only these 4 descriptors into Random Forest inside [`02_Random_Forest.ipynb`](../notebooks/02_Random_Forest.ipynb), test accuracy was **`61.10%`**. Adding `64` spatial CNN features pushed the same Random Forest to **`78.83%`** (`96.1%` CNN vs. `3.9%` statistical split importance).

<p align="center">
  <img src="../assets/figures/eda/02_mean_intensity_histogram.png" width="32%" alt="Mean Brightness Distribution" />
  <img src="../assets/figures/eda/03_contrast_boxplot.png" width="32%" alt="Image Contrast by Class" />
  <img src="../assets/figures/eda/04_texture_boxplot.png" width="32%" alt="Image Texture by Class" />
</p>

![Pearson Correlation Heatmap](../assets/figures/eda/05_correlation_heatmap.png)

---

## 3. Why We Chose Five Different Model Architectures (`02`–`06`)

Because simple pixel averages cannot tell bacterial consolidation from viral lung haze, we tested five progressive architectures on the identical `Train (5,796) / Val (874) / Test (874)` split:

| Model | Features / Backbone | Training & Tuning Setup | Why Included |
| :--- | :--- | :--- | :--- |
| **CNN + Random Forest** (`02`) | 4-block custom CNN (`64`) + `4` grayscale stats | 20-trial CNN search (`RMSprop`, `lr=5e-4`, `bs=32`, `dropout=0.2`) + 25-iter `RandomizedSearchCV` RF (`n_estimators=300`) | Tests whether custom convolutions trained from scratch + EDA features can solve the task |
| **ResNet50 + SVM** (`03`) | Frozen `ResNet50` (`2,048`) + `4` grayscale stats | `StandardScaler -> SVC(RBF)` 5-fold stratified `GridSearchCV` (`C=3.0`, `class_weight=None`) | Tests how far strong frozen ImageNet features + radial decision margins go with no CNN fine-tuning |
| **DenseNet121** (`04`) | Pretrained ImageNet `DenseNet121` | Stage 1 frozen head (`lr=1e-3`) -> Stage 2 unfreeze `conv5_block1+` (`lr=1e-5`, frozen `BatchNorm`) | Tests whether dense feature reuse improves subtle viral vs. bacterial texture patterns |
| **MobileNetV2** (`05`) | Pretrained ImageNet `MobileNetV2` (`~2.2M` params) | Stage 1 head warmup -> Stage 2 top-35 non-BN layers (`lr=3e-5`, `class_weight={0:1.0, 1:1.0, 2:1.25}`) | Tests a lightweight deployment-friendly CNN paired with `Grad-CAM` lung heatmaps |
| **ViT-B/16** (`06`) | `vit_base_patch16_224_imagenet21k` | Stage 1 frozen head warmup (`Adam`, `lr=1e-4`, 4 epochs) -> Stage 2 full unfreeze (`lr=1e-5`, `EarlyStopping patience=3`) | Tests whether global patch self-attention across the whole chest beats local CNN filters |
