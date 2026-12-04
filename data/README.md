# Dataset & Split Setup

## Background & Source

The images come from the pediatric chest X-ray dataset published by **Kermany et al. (2018)** (*Cell*, 172(5), Guangzhou Women and Children's Medical Center, children aged 1–5) and shared on Kaggle as [`paultimothymooney/chest-xray-pneumonia`](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).

While Kaggle organizes folders only into `NORMAL` and `PNEUMONIA`, each pneumonia filename specifies its exact clinical subtype (`bacteria` vs. `virus`), giving three target classes:
- `NORMAL` (`0`) — healthy lungs
- `BACTERIAL` (`1`) — bacterial pneumonia
- `VIRUS` (`2`) — viral pneumonia

---

## What Was Wrong With the Raw Split

Before building any models, our data audit in [`00_Exploratory_Data_Analysis.ipynb`](../notebooks/00_Exploratory_Data_Analysis.ipynb) uncovered three issues in the raw Kaggle folders (`5,216` in `train/`, `624` in `test/`, `16` in `val/`):

1. **The validation folder only had `16` scans** (`8` Normal, `8` Pneumonia) — far too small to guide early stopping or tune hyperparameters reliably.
2. **Exact duplicate images existed (`32` duplicates):** `SHA-256` hashing detected `32` byte-identical scans (`5,856 -> 5,824` unique files, `0` unreadable). If left inside the dataset, identical scans can end up in both training and testing splits.
3. **Strong class imbalance:** Nearly half of the dataset (`47.47%`) is `BACTERIAL` (`2,780` images), compared to `1,583` `NORMAL` (`27.03%`) and `1,493` `VIRUS` (`25.50%`).

---

## How We Built the Clean Benchmark (`01_Data_Prep_and_Split.ipynb`)

To evaluate all five architectures fairly on the exact same patients:
1. Converted all images to `224 x 224` grayscale PNG and stripped the `32` exact `SHA-256` duplicates **before** splitting.
2. Pooled all `5,824` unique images and made a stratified `70 / 15 / 15` split (`random_state=42`): `4,076` Train, `874` Val, `874` Test.
3. Balanced only the `Train` split up to `1,932` images per class (`5,796` total) using mild, realistic transforms (`+/- 11 deg` rotation, `+/- 10%` zoom, `+/- 5%` shift, no vertical flips so lung orientation stays medically accurate).
4. Checked `SHA-256` intersections after splitting to confirm **0 overlapping files** across `Train-Val`, `Train-Test`, and `Val-Test`.

---

## Exact Split Numbers ([`split_summary.csv`](split_summary.csv))

| Split | `NORMAL` | `BACTERIAL` | `VIRUS` | Total | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train (Before Aug)** | 1,105 | 1,932 | 1,039 | **4,076** | Original unique training scans (`70%`) |
| **Train (After Aug)** | **1,932** | **1,932** | **1,932** | **5,796** | Balanced minority classes |
| **Validation** | 237 | 414 | 223 | **874** | 100% real untouched scans (`15%`) |
| **Test** | 237 | 414 | 223 | **874** | 100% real untouched scans (`15%`, locked) |

![Dataset Split Balance](../assets/figures/data_prep/split_balance_chart.png)
![Augmentation Visual Check](../assets/figures/data_prep/augmentation_preview.png)

> **Important Note on Augmentation Balance:** Because `BACTERIAL` already started with `1,932` training scans, only `NORMAL` and `VIRUS` received offline augmented copies in `SPLIT_DATASET.zip`. Read [`experiments/README.md`](../experiments/README.md) to see how that caused Test-Time Augmentation to break — and how symmetric training across all 3 classes fixed it.

---

## Reproducing the Split

Run [`notebooks/01_Data_Prep_and_Split.ipynb`](../notebooks/01_Data_Prep_and_Split.ipynb) in Google Colab or local Jupyter with Kaggle access (`kagglehub`) to download the dataset and regenerate `SPLIT_DATASET.zip`.
