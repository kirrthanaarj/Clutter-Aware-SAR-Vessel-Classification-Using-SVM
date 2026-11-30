"""Statistical + GLCM texture features, computed identically for every patch.

GLCM (Gray-Level Co-occurrence Matrix): P[i, j] = how often grey level i sits next to grey level j
at a fixed offset (distance d, direction theta), normalised to sum to 1. Texture = structure of P.
Quantisation: FIXED linear map 256 -> GLCM_LEVELS bins (level = floor(v * L / 256)). A fixed map
(not per-patch min-max) is used so that absolute brightness is NOT silently removed from the texture
features and every patch is quantised the same way. Matrices are symmetric+normalised and the
four properties are averaged over all (distance, angle) pairs.
"""
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

import config as cfg
from src.preprocessing import load_gray


def statistical_features(img):
    x = img.astype(np.float64)
    return dict(mean=x.mean(), std=x.std(), var=x.var(), min=float(x.min()), max=float(x.max()))


def quantise(img, levels=cfg.GLCM_LEVELS):
    return (img.astype(np.uint16) * levels // 256).astype(np.uint8)


def glcm_features(img, levels=cfg.GLCM_LEVELS, distances=cfg.GLCM_DISTANCES, angles_deg=cfg.GLCM_ANGLES_DEG):
    g = graycomatrix(quantise(img, levels), distances=distances, angles=np.deg2rad(angles_deg),
                     levels=levels, symmetric=True, normed=True)
    p = g.astype(np.float64)
    entropy = -(p * np.log2(np.where(p > 0, p, 1.0))).sum(axis=(0, 1))   # one value per (d, angle)
    return dict(glcm_contrast=graycoprops(g, "contrast").mean(),
                glcm_homogeneity=graycoprops(g, "homogeneity").mean(),
                glcm_energy=graycoprops(g, "energy").mean(),
                glcm_entropy=float(entropy.mean()))


def extract_features(meta, root):
    rows = []
    for r in meta.itertuples():
        img = load_gray(root / r.patch_path)
        d = dict(patch_id=r.patch_id, source_image=r.source_image, class_label=r.class_label,
                 sample_type=r.sample_type, image_split=r.image_split, suspect_unannotated=r.suspect_unannotated,
                 patch_path=r.patch_path)   # patch_path is for visualisation only, never a model input
        d.update(statistical_features(img)); d.update(glcm_features(img))
        rows.append(d)
    combined = pd.DataFrame(rows)
    stat_only = combined[cfg.ID_COLS + ["suspect_unannotated"] + cfg.STAT_COLS].copy()
    return stat_only, combined
