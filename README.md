# Clutter-Aware SAR Vessel Patch Classification Using SVMs

Statistical–Texture Feature Fusion, PCA and Hard-Negative Mining

**Authors:** B. Charita, Kirthanaa R. J., Mamatha T. M.
**Department of Mathematics, Amrita School of Engineering, Amrita Vishwa Vidyapeetham, Bengaluru, Karnataka, India**

---

## 1. Overview

Synthetic Aperture Radar (SAR) images ships as bright targets against a speckled sea, but sea clutter, rocks and coastal structures can look just as bright, so automatic ship detection produces many false alarms. This project studies **patch-level vessel / non-vessel classification** on the SAR Ship Detection Dataset (SSDD) using classical machine learning (Support Vector Machines) instead of deep networks.

Each 64×64 patch is described by hand-crafted features and classified with an SVM. Six configurations are compared to find out which design choices actually reduce false positives.

## 2. Dataset

- **SSDD (SAR Ship Detection Dataset):** 1,160 SAR images with 2,587 annotated ships (VOC-style XML annotations).
- **Split:** image-level 70 % train / 15 % validation / 15 % test, repeated for **3 random seeds (42, 43, 44)**. Splitting by image (not by patch) avoids leakage between sets.
- **Patches:** 64×64 vessel patches around annotated ships; negatives are bright-clutter patches and random background patches.

> The dataset itself is not included in this repository. Download SSDD separately and place it as described in the code.

## 3. Features (9-dimensional fused vector)

| Group | Features |
|---|---|
| Statistical (5) | mean, standard deviation, variance, minimum, maximum |
| GLCM texture (4) | contrast, homogeneity, energy, entropy (averaged over 8 distance–angle combinations) |

All features are standardized using training-set statistics only.

## 4. Experiments

| ID | Features | Model | Negatives |
|---|---|---|---|
| Exp 1 | Statistical (5) | RBF SVM | Original (baseline) |
| Exp 2 | Statistical + GLCM (9) | RBF SVM | Original |
| Exp 3 | Statistical + GLCM (9) | Linear SVM | Original |
| **Exp 5** | Statistical + GLCM (9) → **PCA (5 components)** | RBF SVM | Original |
| Exp 4 (proposed) | Statistical + GLCM (9) | RBF SVM | Original + mined hard negatives |
| Control | Statistical + GLCM (9) | RBF SVM | Original + same number of random extra negatives |

Hyperparameters (C, γ) are tuned by grouped 5-fold cross-validation on the training set and the final model is selected on validation F1. Hard negatives are false positives of the Exp 2 model on a pool of training background patches, with patches flagged as possible unannotated vessels removed.

## 5. Main Results (test set, mean over 3 seeds)

| Configuration | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|
| Exp 1: Statistical, RBF | 0.919 | 0.977 | 0.947 | 0.086 | 0.971 |
| Exp 2: Fusion, RBF | 0.951 | 0.975 | 0.963 | 0.050 | 0.987 |
| Exp 3: Fusion, linear | 0.900 | 0.986 | 0.941 | 0.109 | 0.968 |
| Exp 5: Fusion, PCA (5), RBF | 0.919 | 0.983 | 0.950 | 0.086 | 0.981 |
| Exp 4: Fusion, RBF, hard negatives | 0.980 | 0.930 | 0.954 | 0.019 | 0.989 |
| Control: random extra negatives | 0.958 | 0.974 | 0.966 | 0.043 | 0.986 |

Exact values with standard deviations are in `metrics/final_comparison_mean_std_over_seeds.csv`.

**Key findings**

1. Adding GLCM texture features to the statistical features improves precision (0.919 → 0.951) and lowers the false positive rate (0.086 → 0.050).
2. An RBF kernel works better than a linear kernel (F1 0.963 vs. 0.941).
3. Hard-negative mining mainly shifts the precision–recall trade-off (precision 0.980, recall 0.930); the random-negative control shows that much of its gain comes simply from adding more negatives.
4. **PCA to 5 components (Exp 5) gives no benefit** over the full 9-feature RBF model: precision and FPR fall back to the statistical baseline level, even though 97.7–97.8 % of the variance is retained.

## 6. Repository / Results Structure

```
results/
├── dataset_plots/            # annotated samples, intensity histogram
├── metrics/                  # metrics aggregated over all seeds
│   ├── all_seeds_all_metrics.csv
│   ├── final_comparison_mean_std_over_seeds.csv
│   ├── exp4_minus_exp2_per_seed.csv
│   └── exp5_minus_exp2_per_seed.csv
└── seed_42/ seed_43/ seed_44/
    ├── metrics/              # per-experiment metrics, CV results, predictions,
    │                         # confusion matrices, bootstrap CIs, run_info.json
    ├── models/               # trained pipelines (.joblib), one per experiment
    ├── plots/                # comparison, ROC, PR, confusion matrices,
    │                         # feature distributions, patch samples
    └── hard_negatives/       # selected hard negatives and flagged patches
final_report_math_IEEE_updated.docx   # full report (IEEE format)
```

## 7. Requirements

- Python 3.9+
- numpy, pandas, scikit-learn, scikit-image, matplotlib, joblib

```bash
pip install numpy pandas scikit-learn scikit-image matplotlib joblib
```

## 8. Loading a Trained Model

```python
import joblib
model = joblib.load("results/seed_42/models/exp5_pca_rbf.joblib")
# model.predict(X) expects the 9-D feature vector (5 statistical + 4 GLCM features)
```

## 9. Limitations

- Only binary patch-level classification is tested; there is no full-scene detection or localization.
- Patches use a balanced 1:1 class ratio, so precision would be lower at the real-world scene-level ratio.
- The three seeds repartition the same 1,160 images, so they are not fully independent.
- The number of PCA components in Exp 5 was fixed at five and not tuned.

## 10. Report

The full write-up (literature review, mathematical model, methodology, results and discussion) is in `final_report_math_IEEE_updated.docx`.

## 11. Reference

A. Zhang *et al.*, "SAR ship detection dataset (SSDD): Official release and comprehensive data analysis," *Remote Sensing*, vol. 13, no. 18, 2021.
