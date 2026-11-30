"""Metrics and image-level bootstrap."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def compute_metrics(y, score, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                fpr=fp / (fp + tn) if fp + tn else np.nan,
                roc_auc=roc_auc_score(y, score) if len(set(y)) == 2 else np.nan,
                avg_precision=average_precision_score(y, score) if len(set(y)) == 2 else np.nan,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def _per_image_counts(pred_df):
    d = pred_df.assign(tp=((pred_df.y_true == 1) & (pred_df.y_pred == 1)).astype(int),
                       fp=((pred_df.y_true == 0) & (pred_df.y_pred == 1)).astype(int),
                       fn=((pred_df.y_true == 1) & (pred_df.y_pred == 0)).astype(int),
                       tn=((pred_df.y_true == 0) & (pred_df.y_pred == 0)).astype(int))
    return d.groupby("source_image")[["tp", "fp", "fn", "tn"]].sum().sort_index()


def _m(c):  # c: (..., 4) tp fp fn tn
    tp, fp, fn, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = tp / (tp + fp); rec = tp / (tp + fn); fpr = fp / (fp + tn)
        return dict(precision=prec, recall=rec, fpr=fpr, f1=2 * prec * rec / (prec + rec))


def paired_bootstrap(pred_a, pred_b, n_boot=2000, seed=0):
    """Resample TEST IMAGES (the independent unit) with replacement; report B - A with a 95 % interval.
    Both prediction tables must cover the same patches."""
    ca, cb = _per_image_counts(pred_a), _per_image_counts(pred_b)
    assert list(ca.index) == list(cb.index)
    A, B = ca.to_numpy(), cb.to_numpy()
    idx = np.random.RandomState(seed).randint(0, len(A), (n_boot, len(A)))
    ma, mb = _m(A[idx].sum(1)), _m(B[idx].sum(1))
    obs_a, obs_b = _m(A.sum(0)), _m(B.sum(0))
    out = []
    for k in ("precision", "recall", "fpr", "f1"):
        diff = mb[k] - ma[k]; diff = diff[~np.isnan(diff)]
        out.append(dict(metric=k, observed_diff=float(obs_b[k] - obs_a[k]), ci95_low=float(np.percentile(diff, 2.5)),
                        ci95_high=float(np.percentile(diff, 97.5)), n_images=len(A), n_boot=n_boot))
    return pd.DataFrame(out)


def format_confusion_matrices(metrics, split="test"):
    """Text confusion matrix per experiment (counts come from the saved metrics table)."""
    lines = []
    for r in metrics[metrics.split == split].itertuples():
        lines += [f"Confusion matrix: {r.experiment}  ({split} set)",
                  f"{'':18s}{'Pred non-vessel':>17s}{'Pred vessel':>13s}",
                  f"{'True non-vessel':18s}{r.tn:>17d}{r.fp:>13d}   (TN, FP)",
                  f"{'True vessel':18s}{r.fn:>17d}{r.tp:>13d}   (FN, TP)", ""]
    return "\n".join(lines)


def print_confusion_matrices(metrics, split="test"):
    print("\n" + format_confusion_matrices(metrics, split))


def save_confusion_matrices(metrics, out_dir):
    """Write confusion_matrices_val.txt, confusion_matrices_test.txt and confusion_matrices.csv."""
    from pathlib import Path
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        (out_dir / f"confusion_matrices_{split}.txt").write_text(format_confusion_matrices(metrics, split))
    metrics[["experiment", "split", "tn", "fp", "fn", "tp"]].to_csv(out_dir / "confusion_matrices.csv", index=False)
