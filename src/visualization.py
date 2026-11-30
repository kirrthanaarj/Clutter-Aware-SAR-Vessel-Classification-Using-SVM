"""All figures. Every function saves a PNG and closes the figure."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src.preprocessing import load_gray

NICE = {"exp1_baseline_stat_rbf": "Exp1\nStat, RBF", "exp2_fusion_rbf": "Exp2\nStat+GLCM, RBF",
        "exp3_fusion_linear": "Exp3\nStat+GLCM, Linear", "exp4_fusion_rbf_hnm": "Exp4 (proposed)\nStat+GLCM, RBF, HNM",
        "ctrl_random_negatives": "Control\nRandom extra neg.", "exp5_pca_rbf": "Exp5\nPCA(5)+RBF"}


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_annotated_samples(images_df, boxes_df, raw_dir, path, n=6, seed=0):
    sel = images_df.sample(min(n, len(images_df)), random_state=seed)
    cols = 3; rows = int(np.ceil(len(sel) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows)); axs = np.atleast_1d(axs).ravel()
    for ax, r in zip(axs, sel.itertuples()):
        ax.imshow(load_gray(Path(raw_dir) / r.image_path), cmap="gray", vmin=0, vmax=255)
        for b in boxes_df[boxes_df.image_id == r.image_id].itertuples():
            ax.add_patch(plt.Rectangle((b.xmin, b.ymin), b.w, b.h, fill=False, ec="red", lw=1.2))
        ax.set_title(f"{r.image_id}  ({r.n_boxes} ships, {r.width}x{r.height}px)", fontsize=9); ax.axis("off")
    for ax in axs[len(sel):]:
        ax.axis("off")
    fig.suptitle("Original SAR images with annotated ship boxes (red)")
    _save(fig, path)


def plot_intensity_distributions(images_df, raw_dir, path, n=40, seed=0):
    sel = images_df.sample(min(n, len(images_df)), random_state=seed)
    h = np.zeros(256)
    for r in sel.itertuples():
        h += np.bincount(load_gray(Path(raw_dir) / r.image_path).ravel(), minlength=256)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(np.arange(256), h / h.sum(), width=1.0); ax.set_yscale("log")
    ax.set_xlabel("Pixel intensity (8-bit grey level)"); ax.set_ylabel("Fraction of pixels (log)")
    ax.set_title(f"Pooled intensity histogram of {len(sel)} images (SAR is heavily skewed: speckle + bright targets)")
    _save(fig, path)


def _read(root, rel):
    return cv2.imread(str(Path(root) / rel), cv2.IMREAD_GRAYSCALE)


def plot_patch_grid(df, root, path, title, n=16, seed=0, subtitle_col=None):
    sel = df.sample(min(n, len(df)), random_state=seed) if len(df) else df
    cols = 8; rows = max(1, int(np.ceil(len(sel) / cols)))
    fig, axs = plt.subplots(rows, cols, figsize=(1.8 * cols, 1.9 * rows)); axs = np.atleast_1d(axs).ravel()
    for ax in axs:
        ax.axis("off")
    for ax, r in zip(axs, sel.to_dict("records")):
        ax.imshow(_read(root, r["patch_path"]), cmap="gray", vmin=0, vmax=255)
        if subtitle_col:
            v = r[subtitle_col]; ax.set_title(f"{v:.2f}" if isinstance(v, float) else str(v), fontsize=7)
    fig.suptitle(title); _save(fig, path)


def plot_feature_distributions(df, cols, path, title):
    n = len(cols); ncol = 3; nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.3 * nrow)); axs = np.atleast_1d(axs).ravel()
    for ax, c in zip(axs, cols):
        lo, hi = np.percentile(df[c], [0.5, 99.5]); hi = hi if hi > lo else lo + 1.0; bins = np.linspace(lo, hi, 40)
        for lab, name, col in ((0, "Non-vessel", "tab:blue"), (1, "Vessel", "tab:red")):
            ax.hist(df.loc[df.class_label == lab, c], bins=bins, alpha=0.55, density=True, label=name, color=col)
        ax.set_xlabel(c); ax.set_ylabel("Density"); ax.legend(fontsize=7)
    for ax in axs[n:]:
        ax.axis("off")
    fig.suptitle(title); _save(fig, path)


def plot_confusion_matrices(cms, path, title="Confusion matrices (test set)"):
    fig, axs = plt.subplots(1, len(cms), figsize=(3.6 * len(cms), 3.6)); axs = np.atleast_1d(axs)
    for ax, (name, cm) in zip(axs, cms.items()):
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=12)
        ax.set_xticks([0, 1], ["Pred non-vessel", "Pred vessel"], fontsize=7)
        ax.set_yticks([0, 1], ["True non-vessel", "True vessel"], fontsize=7); ax.set_title(NICE.get(name, name), fontsize=8)
    fig.suptitle(title); _save(fig, path)


def plot_curves(preds, path_roc, path_pr, split="test"):
    fig1, a1 = plt.subplots(figsize=(5.5, 5)); fig2, a2 = plt.subplots(figsize=(5.5, 5))
    for name, d in preds.items():
        d = d[d.split == split]
        fpr, tpr, _ = roc_curve(d.y_true, d.score); a1.plot(fpr, tpr, label=NICE.get(name, name).replace("\n", " "))
        p, r, _ = precision_recall_curve(d.y_true, d.score); a2.plot(r, p, label=NICE.get(name, name).replace("\n", " "))
    a1.plot([0, 1], [0, 1], "k--", lw=0.8); a1.set_xlabel("False positive rate"); a1.set_ylabel("True positive rate (recall)")
    a1.set_title(f"ROC curves ({split} set)"); a1.legend(fontsize=7)
    a2.set_xlabel("Recall"); a2.set_ylabel("Precision"); a2.set_title(f"Precision-recall curves ({split} set)"); a2.legend(fontsize=7)
    _save(fig1, path_roc); _save(fig2, path_pr)


def plot_comparison_bars(metrics, path, split="test", cols=("accuracy", "precision", "recall", "f1", "fpr")):
    m = metrics[metrics.split == split]
    x = np.arange(len(m)); w = 0.8 / len(cols)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, c in enumerate(cols):
        ax.bar(x + i * w, m[c], w, label=c)
    ax.set_xticks(x + 0.4 - w / 2, [NICE.get(e, e) for e in m.experiment], fontsize=8)
    ax.set_ylabel("Score (FPR: lower is better)"); ax.set_ylim(0, 1.05); ax.legend(ncol=len(cols), fontsize=8)
    ax.set_title(f"Model comparison on the {split} set"); _save(fig, path)


def plot_before_after(metrics, path, before="exp2_fusion_rbf", after="exp4_fusion_rbf_hnm"):
    cols = ["precision", "recall", "f1", "fpr"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, split in zip(axs, ("val", "test")):
        b = metrics[(metrics.experiment == before) & (metrics.split == split)][cols].iloc[0]
        a = metrics[(metrics.experiment == after) & (metrics.split == split)][cols].iloc[0]
        x = np.arange(len(cols))
        ax.bar(x - 0.2, b, 0.4, label="Before mining (Exp2)"); ax.bar(x + 0.2, a, 0.4, label="After mining (Exp4)")
        ax.set_xticks(x, cols); ax.set_title(f"{split} set"); ax.set_ylim(0, 1.05)
    axs[0].set_ylabel("Score (FPR: lower is better)"); axs[0].legend(fontsize=8)
    fig.suptitle("Effect of hard-negative mining"); _save(fig, path)
