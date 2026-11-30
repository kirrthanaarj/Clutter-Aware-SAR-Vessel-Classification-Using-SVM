"""Print and DISPLAY confusion matrices from saved results (no retraining needed).

    python show_confusion_matrices.py                 # seed 42, test set
    python show_confusion_matrices.py --seed 43 --split val
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as cfg
from src import evaluation as ev
from src.visualization import NICE

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=cfg.PRIMARY_SEED)
ap.add_argument("--split", default="test", choices=["val", "test"])
a = ap.parse_args()

metrics = pd.read_csv(cfg.results_dir(a.seed) / "metrics" / "all_metrics.csv")
ev.print_confusion_matrices(metrics, a.split)
ev.save_confusion_matrices(metrics, cfg.results_dir(a.seed) / "metrics")

m = metrics[metrics.split == a.split]
fig, axs = plt.subplots(1, len(m), figsize=(3.6 * len(m), 3.8)); axs = np.atleast_1d(axs)
for ax, r in zip(axs, m.itertuples()):
    cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Pred non-vessel", "Pred vessel"], fontsize=7)
    ax.set_yticks([0, 1], ["True non-vessel", "True vessel"], fontsize=7)
    ax.set_title(NICE.get(r.experiment, r.experiment), fontsize=8)
fig.suptitle(f"Confusion matrices ({a.split} set, seed {a.seed})")
fig.tight_layout(); plt.show()
