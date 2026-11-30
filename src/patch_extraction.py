"""Positive / negative / hard-negative-pool patch extraction.

Design decisions (explained in README):
* Positive window  : square, centred on the box, side = CONTEXT_FACTOR * max(w, h), shifted (not
                     cropped) to stay inside the image, then verified to contain the whole box.
* Negative window  : side drawn from the *training* distribution of positive window sides, so that
                     'window size before resizing' carries no class information. Must not come
                     within NEG_MARGIN px of ANY annotated box (zero-area intersection test).
* Half of the negatives are centred on bright pixels -> 'confusing' background (land, sea-clutter
  streaks, unannotated bright targets); the other half are random.
* is_suspect(): crude blob heuristic that flags negatives that may contain an UNANNOTATED vessel.
"""
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.preprocessing import load_gray

log = logging.getLogger(__name__)


def _resize(crop, size):
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp)


def _inter(a, b):  # strict positive-area intersection of (x0,y0,x1,y1) boxes
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def positive_window(box, H, W, context, min_window):
    """Return (x0, y0, side) or None. Guarantees the box lies completely inside the window."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    side = int(np.ceil(max(max(bw, bh) * context, min_window)))
    side = min(side, H, W)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = int(np.clip(round(cx - side / 2), 0, W - side))
    y0 = int(np.clip(round(cy - side / 2), 0, H - side))
    if x0 > box[0] or y0 > box[1] or x0 + side < box[2] or y0 + side < box[3]:
        return None
    return x0, y0, side


def sample_negative_windows(H, W, expanded, n, side_pool, rng, bright_xy, bright_fraction,
                            max_tries, max_iou, existing):
    out, wins, tries = [], list(existing), 0
    while len(out) < n and tries < max_tries * max(n, 1):
        tries += 1
        side = int(min(rng.choice(side_pool), H, W))
        if bright_xy is not None and len(bright_xy[0]) and rng.random() < bright_fraction:
            i = int(rng.integers(len(bright_xy[0])))
            cy, cx, kind = int(bright_xy[0][i]), int(bright_xy[1][i]), "bright_background"
        else:
            cx, cy, kind = int(rng.integers(0, W)), int(rng.integers(0, H)), "random_background"
        x0 = int(np.clip(cx - side // 2, 0, W - side)); y0 = int(np.clip(cy - side // 2, 0, H - side))
        win = (x0, y0, x0 + side, y0 + side)
        if any(_inter(win, b) for b in expanded):
            continue
        if any(_iou(win, w) > max_iou for w in wins):
            continue
        out.append((win, kind)); wins.append(win)
    return out


def is_suspect(img, win, thr, area_range):
    """True if the crop holds a compact bright blob of ship-like size that does not touch the crop
    border -> possibly an unannotated vessel. A heuristic for flagging, NOT a detector."""
    x0, y0, x1, y1 = win
    crop = (img[y0:y1, x0:x1] > thr).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
    h, w = crop.shape
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if not touches and area_range[0] <= area <= area_range[1] and max(bw, bh) / max(1, min(bw, bh)) <= 6:
            return True
    return False


def extract_all(images_df, boxes_df, split_df, seed, raw_dir, out_dir, root, cfg):
    """Cut all patches for one seed. Returns the metadata DataFrame (also saved by the caller)."""
    out_dir, raw_dir, root = Path(out_dir), Path(raw_dir), Path(root)
    imgs = images_df.merge(split_df, on="image_id").sort_values("image_id").reset_index(drop=True)
    boxes_by_img = {k: g for k, g in boxes_df.groupby("image_id")}

    # ---- statistics from TRAIN images only (no information flows from val/test) ----
    tr = imgs[imgs.image_split == "train"]
    side_pool, areas = [], []
    for r in tr.itertuples():
        for b in boxes_by_img.get(r.image_id, pd.DataFrame()).itertuples():
            w = positive_window((b.xmin, b.ymin, b.xmax, b.ymax), r.height, r.width, cfg.CONTEXT_FACTOR, cfg.MIN_WINDOW)
            if w:
                side_pool.append(w[2])
            areas.append(b.w * b.h)
    side_pool = np.array(side_pool, dtype=int)
    area_range = (0.5 * np.percentile(areas, cfg.SUSPECT_AREA_LO_PCT), 1.5 * np.percentile(areas, cfg.SUSPECT_AREA_HI_PCT))
    log.info("Train window sides: median=%d, range=[%d,%d]; suspect blob area range=%s",
             np.median(side_pool), side_pool.min(), side_pool.max(), tuple(round(a, 1) for a in area_range))

    rows, shortfall = [], 0

    def save(patch, split, folder, pid):
        d = out_dir / split / folder
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{pid}.png"
        cv2.imwrite(str(p), patch)
        return p.relative_to(root).as_posix()

    for i, r in enumerate(imgs.itertuples()):
        img = load_gray(raw_dir / r.image_path)
        H, W = img.shape
        rng = np.random.default_rng([seed, i])
        bx = boxes_by_img.get(r.image_id)
        boxes = [] if bx is None else [(b.xmin, b.ymin, b.xmax, b.ymax) for b in bx.itertuples()]
        box_ids = [] if bx is None else list(bx.box_id)
        m = cfg.NEG_MARGIN
        expanded = [(max(0, a - m), max(0, b - m), min(W, c + m), min(H, d + m)) for a, b, c, d in boxes]
        pos_wins = []
        for bid, box, eb in zip(box_ids, boxes, expanded):
            w = positive_window(box, H, W, cfg.CONTEXT_FACTOR, cfg.MIN_WINDOW)
            if w is None:
                log.warning("Box %s cannot be fully contained in a window; skipped", bid); continue
            x0, y0, s = w
            pos_wins.append((x0, y0, x0 + s, y0 + s))
            pid = f"{bid}_pos"
            rows.append(dict(patch_id=pid, source_image=r.image_id, box_id=bid,
                             bounding_box=",".join(f"{v:.1f}" for v in box), window=f"{x0},{y0},{x0+s},{y0+s}",
                             class_label=1, sample_type="vessel", image_split=r.image_split,
                             window_side=s, suspect_unannotated=False,
                             patch_path=save(_resize(img[y0:y0+s, x0:x0+s], cfg.PATCH_SIZE), r.image_split, "vessel", pid)))
        n_pos = len(pos_wins)
        if n_pos == 0:
            continue
        blur = cv2.GaussianBlur(img, (5, 5), 0)
        bright_xy = np.nonzero(blur >= np.percentile(blur, cfg.BRIGHT_PERCENTILE))
        thr = img.mean() + cfg.SUSPECT_K_SIGMA * img.std()

        n_neg = max(1, int(round(cfg.NEG_PER_POS[r.image_split] * n_pos)))
        negs = sample_negative_windows(H, W, expanded, n_neg, side_pool, rng, bright_xy, cfg.BRIGHT_NEG_FRACTION,
                                       cfg.NEG_MAX_TRIES, cfg.NEG_MAX_IOU, pos_wins)
        shortfall += n_neg - len(negs)
        groups = [(negs, "negative", "non_vessel", "neg")]
        if r.image_split == "train":       # hard-negative pool: TRAIN IMAGES ONLY
            n_pool = max(1, int(round(cfg.HN_POOL_PER_POS * n_pos)))
            pool = sample_negative_windows(H, W, expanded, n_pool, side_pool, rng, bright_xy,
                                           cfg.HN_POOL_BRIGHT_FRACTION, cfg.NEG_MAX_TRIES, cfg.NEG_MAX_IOU,
                                           pos_wins + [w for w, _ in negs])
            groups.append((pool, "hn_pool", "hn_pool", "pool"))
        for wins, stype, folder, tag in groups:
            for k, (win, kind) in enumerate(wins):
                x0, y0, x1, y1 = win
                pid = f"{r.image_id}_{tag}{k}"
                rows.append(dict(patch_id=pid, source_image=r.image_id, box_id="", bounding_box="",
                                 window=f"{x0},{y0},{x1},{y1}", class_label=0,
                                 sample_type=stype if stype == "hn_pool" else kind, image_split=r.image_split,
                                 window_side=x1 - x0, suspect_unannotated=is_suspect(img, win, thr, area_range),
                                 patch_path=save(_resize(img[y0:y1, x0:x1], cfg.PATCH_SIZE), r.image_split, folder, pid)))
    meta = pd.DataFrame(rows)
    log.info("Negative shortfall (could not place) = %d windows", shortfall)
    return meta
