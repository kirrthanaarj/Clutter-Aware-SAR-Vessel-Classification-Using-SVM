"""Hyper-parameter search and the explicit soft-margin objective.

Soft-margin SVM (primal):   min_{w,b,xi}  1/2 ||w||^2 + C * sum_i xi_i
                            s.t.  y_i (w^T phi(x_i) + b) >= 1 - xi_i ,  xi_i >= 0 ,  y_i in {-1,+1}
At the optimum xi_i = max(0, 1 - y_i f(x_i)) (hinge loss), f(x) = w^T phi(x) + b, so the objective can
be evaluated from a fitted model. scikit-learn solves the DUAL (libsvm), where
w = sum_i alpha_i y_i phi(x_i)  =>  ||w||^2 = a^T K a with a = dual_coef_ and K the kernel matrix of
the support vectors. `soft_margin_objective` recomputes the primal value this way as a transparent
check of what the optimiser minimised.
"""
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

import config as cfg
from src.svm_training import make_pipeline

log = logging.getLogger(__name__)
_METRIC = {"f1": f1_score, "precision": precision_score, "recall": recall_score}


def soft_margin_objective(pipe, X, y01):
    scaler, svc = pipe.named_steps["scaler"], pipe.named_steps["svm"]
    Xs, y = scaler.transform(X), np.where(y01 == 1, 1.0, -1.0)
    if "pca" in pipe.named_steps:
        Xs = pipe.named_steps["pca"].transform(Xs)
    f = svc.decision_function(Xs)
    slack = np.maximum(0.0, 1.0 - y * f)
    if svc.kernel == "linear":
        w = svc.coef_.ravel(); w2 = float(w @ w)
    else:
        g = svc._gamma if isinstance(svc.gamma, str) else float(svc.gamma)
        a = svc.dual_coef_.ravel(); sv = svc.support_vectors_
        w2 = float(a @ rbf_kernel(sv, sv, gamma=g) @ a)
    return dict(w_norm_sq=w2, margin_width=2.0 / np.sqrt(w2) if w2 > 0 else np.inf,
                bias_b=float(svc.intercept_[0]), slack_sum=float(slack.sum()),
                n_margin_violations=int((slack > 0).sum()), n_support_vectors=int(svc.n_support_.sum()),
                C=float(svc.C), primal_objective=0.5 * w2 + float(svc.C) * float(slack.sum()))


def tune_and_select(X_tr, y_tr, g_tr, X_va, y_va, kernel, seed, pca_components=None):
    """1) grouped, stratified K-fold grid search on TRAIN only (shortlist by CV score);
    2) refit the top-K shortlisted configs on all TRAIN, rank them on VALIDATION; return the best.
    Returns (fitted_pipeline, cv_results_df, validation_table_df)."""
    grid = cfg.GRID_RBF if kernel == "rbf" else cfg.GRID_LINEAR
    cv = StratifiedGroupKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=seed)
    gs = GridSearchCV(make_pipeline(kernel, pca_components=pca_components), grid, cv=cv, scoring=cfg.CV_SCORING, refit=False, n_jobs=cfg.N_JOBS)
    gs.fit(X_tr, y_tr, groups=g_tr)
    cvdf = pd.DataFrame(gs.cv_results_).sort_values("rank_test_score")
    rows, best, best_val = [], None, -np.inf
    for _, r in cvdf.head(cfg.TOP_K_VALIDATE).iterrows():
        p = make_pipeline(kernel, pca_components=pca_components)
        p.set_params(**r["params"]).fit(X_tr, y_tr)
        v = _METRIC[cfg.SELECTION_METRIC](y_va, p.predict(X_va), zero_division=0)
        rows.append(dict(**r["params"], cv_mean=r["mean_test_score"], cv_std=r["std_test_score"], val_score=v))
        if v > best_val:
            best, best_val = p, v
    return best, cvdf, pd.DataFrame(rows)
