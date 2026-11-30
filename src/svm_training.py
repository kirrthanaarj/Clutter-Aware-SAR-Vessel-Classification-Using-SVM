"""Pipeline construction and small data helpers for the SVM."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config as cfg


def make_pipeline(kernel, C=1.0, gamma="scale", pca_components=None):
    """StandardScaler lives INSIDE the pipeline -> inside every CV fold it is fitted on that
    fold's training part only. Decision scores (not probabilities) are used for ROC/PR."""
    svc = SVC(kernel=kernel, C=C, class_weight=cfg.CLASS_WEIGHT, cache_size=500)
    if kernel == "rbf":
        svc.set_params(gamma=gamma)
    steps = [("scaler", StandardScaler())]
    if pca_components:      # Exp 5: PCA is fitted inside the pipeline, i.e. on each training fold only
        steps.append(("pca", PCA(n_components=pca_components, random_state=0)))
    return Pipeline(steps + [("svm", svc)])


def xy_groups(df, cols):
    return df[cols].to_numpy(dtype=float), df["class_label"].to_numpy(dtype=int), df["source_image"].to_numpy()


def assert_no_group_overlap(**splits):
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = set(splits[a].source_image) & set(splits[b].source_image)
            assert not inter, f"LEAKAGE: {len(inter)} source images shared between {a} and {b}"
