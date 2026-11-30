"""The four experiments (+ optional control). One call = one seed."""
import json
import logging

import joblib
import pandas as pd

import config as cfg
from src import evaluation as ev
from src.hard_negative_mining import load_exclusions, mine_hard_negatives
from src.optimization import soft_margin_objective, tune_and_select
from src.svm_training import assert_no_group_overlap, xy_groups

log = logging.getLogger(__name__)
FUSED = cfg.STAT_COLS + cfg.GLCM_COLS
SPECS = {
    "exp1_baseline_stat_rbf": dict(cols=cfg.STAT_COLS, kernel="rbf"),
    "exp2_fusion_rbf": dict(cols=FUSED, kernel="rbf"),
    "exp3_fusion_linear": dict(cols=FUSED, kernel="linear"),
    "exp5_pca_rbf": dict(cols=FUSED, kernel="rbf", pca=cfg.PCA_COMPONENTS),   # 9 features -> PCA(5) -> RBF SVM
}


def run_experiments(seed):
    fdir, rdir = cfg.feature_dir(seed), cfg.results_dir(seed)
    for sub in ("models", "metrics", "plots", "hard_negatives"):
        (rdir / sub).mkdir(parents=True, exist_ok=True)
    feats = pd.read_csv(fdir / "features_combined.csv")
    base, pool = feats[feats.sample_type != "hn_pool"], feats[feats.sample_type == "hn_pool"]
    tr, va, te = (base[base.image_split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    assert_no_group_overlap(train=tr, val=va, test=te)
    log.info("seed %d | train %d (pos %d) | val %d | test %d | HN pool %d", seed, len(tr),
             tr.class_label.sum(), len(va), len(te), len(pool))

    metrics_rows, pred_rows, fitted, info = [], [], {}, {}

    def fit_eval(name, cols, kernel, df_tr, extra=None, pca=None):
        Xtr, ytr, gtr = xy_groups(df_tr, cols); Xva, yva, _ = xy_groups(va, cols); Xte, yte, _ = xy_groups(te, cols)
        model, cvdf, valtab = tune_and_select(Xtr, ytr, gtr, Xva, yva, kernel, seed, pca_components=pca)
        cvdf.drop(columns=["params"]).to_csv(rdir / "metrics" / f"cv_{name}.csv", index=False)
        valtab.to_csv(rdir / "metrics" / f"validation_candidates_{name}.csv", index=False)
        joblib.dump(dict(model=model, columns=cols), rdir / "models" / f"{name}.joblib")
        obj = soft_margin_objective(model, Xtr, ytr)
        best = {k.replace("svm__", ""): v for k, v in model.get_params().items() if k == "svm__C" or (k == "svm__gamma" and kernel == "rbf")}
        for split, df, X, y in (("val", va, Xva, yva), ("test", te, Xte, yte)):
            score = model.decision_function(X); pred = (score > 0).astype(int)
            metrics_rows.append(dict(experiment=name, split=split, kernel=kernel, n_features=len(cols),
                                     n_train=len(df_tr), n_train_neg=int((ytr == 0).sum()), **best,
                                     **ev.compute_metrics(y, score, pred), **(extra or {})))
            pred_rows.append(pd.DataFrame(dict(experiment=name, split=split, patch_id=df.patch_id,
                                               source_image=df.source_image, y_true=y, score=score, y_pred=pred)))
        info[name] = dict(best_params=best, objective=obj)
        if pca:
            info[name]["pca_explained_variance_ratio"] = [float(v) for v in model.named_steps["pca"].explained_variance_ratio_]
        log.info("%s | best %s | val %s=%.3f", name, best, cfg.SELECTION_METRIC, valtab.val_score.max())
        return model

    for name, s in SPECS.items():
        fitted[name] = fit_eval(name, s["cols"], s["kernel"], tr, pca=s.get("pca"))

    # ---- Experiment 4: hard-negative mining, TRAIN images only ----
    excl = load_exclusions(rdir / "hard_negatives" / "manual_exclude_ids.txt")
    sel, summ = mine_hard_negatives(fitted["exp2_fusion_rbf"], pool, FUSED, cfg.HN_MAX_ADD,
                                    cfg.HN_EXCLUDE_SUSPECTS, excl)
    sel.to_csv(rdir / "hard_negatives" / "selected_hard_negatives.csv", index=False)
    log.info("Hard-negative mining: %s", summ)
    tr4 = pd.concat([tr, sel.drop(columns=["score", "pred"]).assign(sample_type="hard_negative")], ignore_index=True)
    assert (tr4.image_split == "train").all()
    fit_eval("exp4_fusion_rbf_hnm", FUSED, "rbf", tr4, extra=dict(n_hard_neg_added=len(sel)))
    if cfg.RUN_RANDOM_NEGATIVE_CONTROL and len(sel):
        cand = pool[~pool.suspect_unannotated & ~pool.patch_id.isin(excl)]
        rnd = cand.sample(min(len(sel), len(cand)), random_state=seed)
        fit_eval("ctrl_random_negatives", FUSED, "rbf", pd.concat([tr, rnd], ignore_index=True),
                 extra=dict(n_hard_neg_added=len(rnd)))

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(rdir / "metrics" / "all_metrics.csv", index=False)
    preds = pd.concat(pred_rows, ignore_index=True); preds.to_csv(rdir / "metrics" / "predictions.csv", index=False)
    json.dump(dict(mining=summ, experiments=info), open(rdir / "metrics" / "run_info.json", "w"), indent=2, default=float)

    t = preds[preds.split == "test"]
    boot = ev.paired_bootstrap(t[t.experiment == "exp2_fusion_rbf"].reset_index(drop=True),
                               t[t.experiment == "exp4_fusion_rbf_hnm"].reset_index(drop=True), seed=seed)
    boot.to_csv(rdir / "metrics" / "bootstrap_exp4_minus_exp2.csv", index=False)
    boot5 = ev.paired_bootstrap(t[t.experiment == "exp2_fusion_rbf"].reset_index(drop=True),
                                t[t.experiment == "exp5_pca_rbf"].reset_index(drop=True), seed=seed)
    boot5.to_csv(rdir / "metrics" / "bootstrap_exp5_minus_exp2.csv", index=False)
    return metrics, preds
