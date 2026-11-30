"""Image loading, image-level splitting and intensity inspection."""
import cv2
import numpy as np
import pandas as pd


def load_gray(path):
    """Load any image as a single-channel uint8 array (SAR amplitude/intensity, 0-255)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint16:
        img = np.round(img / 257.0).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def make_image_split(image_ids, seed, ratios):
    """Seeded, image-level split. Returns DataFrame[image_id, image_split].

    Done BEFORE any patch exists, so patches of one image can never land in two sets."""
    ids = sorted(image_ids)
    perm = np.random.RandomState(seed).permutation(len(ids))
    n = len(ids)
    n_tr, n_va = int(round(n * ratios["train"])), int(round(n * ratios["val"]))
    split = np.empty(n, dtype=object)
    split[perm[:n_tr]] = "train"
    split[perm[n_tr:n_tr + n_va]] = "val"
    split[perm[n_tr + n_va:]] = "test"
    return pd.DataFrame({"image_id": ids, "image_split": split})


def intensity_summary(images_df, raw_dir, n_max=None, seed=0):
    """Per-image intensity statistics (mean, std, percentiles, saturation) for dataset inspection."""
    from pathlib import Path
    df = images_df if n_max is None or len(images_df) <= n_max else images_df.sample(n_max, random_state=seed)
    rows = []
    for r in df.itertuples():
        im = load_gray(Path(raw_dir) / r.image_path)
        rows.append(dict(image_id=r.image_id, mean=im.mean(), std=im.std(), p1=np.percentile(im, 1),
                         p99=np.percentile(im, 99), min=int(im.min()), max=int(im.max()),
                         frac_saturated=float((im == 255).mean()), frac_zero=float((im == 0).mean())))
    return pd.DataFrame(rows)
