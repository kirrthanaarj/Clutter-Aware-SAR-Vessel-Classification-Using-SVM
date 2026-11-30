"""Hard-negative mining (training images only).

A *hard negative* is a patch that is KNOWN to be background (it was cut away from every annotation)
but that the current model calls 'vessel' (false positive). Adding these to the training set shows the
SVM exactly the confusing cases it gets wrong, which pushes the decision boundary away from them.
Safeguards: pool is train-only (asserted); suspect patches (possible unannotated ships) are skipped;
a human review list (manual_exclude_ids.txt) is honoured; counts are returned for the report.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def load_exclusions(path):
    p = Path(path)
    return set(l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")) if p.exists() else set()


def mine_hard_negatives(model, pool_df, cols, max_add, exclude_suspects=True, exclude_ids=()):
    assert (pool_df.image_split == "train").all(), "Hard negatives may only be mined from TRAIN images"
    assert (pool_df.class_label == 0).all(), "Pool must contain only background patches"
    scores = model.decision_function(pool_df[cols].to_numpy(dtype=float))
    d = pool_df.assign(score=scores, pred=(scores > 0).astype(int))
    fp = d[d.pred == 1]
    n_susp = int(fp.suspect_unannotated.sum()) if exclude_suspects else 0
    if exclude_suspects:
        fp = fp[~fp.suspect_unannotated]
    n_manual = int(fp.patch_id.isin(exclude_ids).sum())
    fp = fp[~fp.patch_id.isin(exclude_ids)].sort_values("score", ascending=False)
    selected = fp.head(max_add).copy()
    summary = dict(pool_size=len(d), pool_false_positives=int(d.pred.sum()),
                   pool_fp_rate_before=float(d.pred.mean()), removed_suspect=n_susp,
                   removed_manual=n_manual, selected=len(selected))
    return selected, summary
