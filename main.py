"""Entry point.  python main.py --stage all --seeds 42 43 44
Stages: inspect | patches | features | train | plots | summary | all"""
import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

import config as cfg
from src import dataset_loader as dl, preprocessing as pp, patch_extraction as pe, feature_extraction as fe
from src import visualization as vz
from src import evaluation as ev
from src.experiments import run_experiments

log = logging.getLogger("main")


def load_catalog(raw_dir):
    cache_i, cache_b = cfg.PROCESSED_DIR / "images.csv", cfg.PROCESSED_DIR / "boxes.csv"
    if cache_i.exists() and cache_b.exists():
        return pd.read_csv(cache_i, dtype={"image_id": str}), pd.read_csv(cache_b, dtype={"image_id": str})
    raise SystemExit("Run `python main.py --stage inspect` first.")


def stage_inspect(raw_dir):
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    images, boxes, rep = dl.discover_dataset(raw_dir)
    images.to_csv(cfg.PROCESSED_DIR / "images.csv", index=False); boxes.to_csv(cfg.PROCESSED_DIR / "boxes.csv", index=False)
    inten = pp.intensity_summary(images, raw_dir, n_max=300)
    inten.to_csv(cfg.PROCESSED_DIR / "intensity_summary.csv", index=False)
    lines = ["DATASET INSPECTION REPORT (generated from the files on disk)", "=" * 60]
    lines += [f"{k}: {v}" for k, v in rep.items()]
    lines += ["", f"image sizes (w x h) -> count:\n{images.groupby(['width', 'height']).size().sort_values(ascending=False).head(10).to_string()}",
              f"\nchannels: {images.channels.value_counts().to_dict()} | dtypes: {images.dtype.value_counts().to_dict()}",
              f"annotation formats: {boxes.fmt.value_counts().to_dict()} | labels: {boxes.label.value_counts().to_dict()}",
              f"ships per image:\n{images.n_boxes.describe().to_string()}",
              f"\nbox width/height (px):\n{boxes[['w', 'h']].describe().to_string()}",
              f"\nimages where XML size != real size: {int(((images.xml_width != images.width) | (images.xml_height != images.height)).sum())}",
              f"\nintensity summary (mean over {len(inten)} sampled images):\n{inten.drop(columns='image_id').mean().to_string()}",
              "\nNOTE: no scene/acquisition metadata is read; images from the same original scene cannot be grouped."]
    txt = "\n".join(lines)
    (cfg.PROCESSED_DIR / "dataset_report.txt").write_text(txt); print(txt)
    plots = cfg.RESULTS_ROOT / "dataset_plots"
    vz.plot_annotated_samples(images, boxes, raw_dir, plots / "annotated_samples.png")
    vz.plot_intensity_distributions(images, raw_dir, plots / "intensity_histogram.png")


def stage_patches(raw_dir, seed):
    images, boxes = load_catalog(raw_dir)
    split = pp.make_image_split(images.image_id, seed, cfg.SPLIT_RATIOS)
    split.to_csv(cfg.split_csv(seed), index=False)
    pdir = cfg.patch_dir(seed)
    meta = pe.extract_all(images, boxes, split, seed, raw_dir, pdir, cfg.ROOT, cfg)
    meta.to_csv(pdir / "patch_metadata.csv", index=False)
    print(meta.groupby(["image_split", "sample_type"]).size().unstack(fill_value=0))
    r = cfg.results_dir(seed) / "plots"
    for st in ("vessel", "random_background", "bright_background"):
        d = meta[meta.sample_type == st]
        if len(d):
            vz.plot_patch_grid(d, cfg.ROOT, r / f"patches_{st}.png", f"Sample '{st}' patches ({cfg.PATCH_SIZE}x{cfg.PATCH_SIZE})", n=24)
    sus = meta[(meta.sample_type != "vessel") & meta.suspect_unannotated]
    log.info("Negatives flagged as possible unannotated vessels: %d", len(sus))


def stage_features(seed):
    pdir, fdir = cfg.patch_dir(seed), cfg.feature_dir(seed)
    fdir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(pdir / "patch_metadata.csv", dtype={"source_image": str})
    stat, comb = fe.extract_features(meta, cfg.ROOT)
    stat.to_csv(fdir / "features_statistical.csv", index=False); comb.to_csv(fdir / "features_combined.csv", index=False)
    log.info("features saved: %s", comb.shape)


def stage_train(seed):
    m, _ = run_experiments(seed)
    print(m[m.split == "test"][["experiment", "precision", "recall", "f1", "fpr", "accuracy", "roc_auc"]].round(4).to_string(index=False))
    cmp_ = m[m.experiment.isin(["exp2_fusion_rbf", "exp5_pca_rbf"])]
    print("\nExp 2 (9 features, RBF) vs Exp 5 (PCA to 5 components, RBF):")
    print(cmp_[["experiment", "split", "precision", "recall", "f1", "fpr", "accuracy", "roc_auc"]].round(4).to_string(index=False))
    ev.print_confusion_matrices(m, "test")
    ev.save_confusion_matrices(m, cfg.results_dir(seed) / "metrics")


def stage_plots(seed):
    fdir, rdir = cfg.feature_dir(seed), cfg.results_dir(seed)
    feats = pd.read_csv(fdir / "features_combined.csv", dtype={"source_image": str})
    base = feats[(feats.sample_type != "hn_pool") & (feats.image_split == "train")]
    vz.plot_feature_distributions(base, cfg.STAT_COLS, rdir / "plots" / "stat_feature_distributions.png", "Statistical features (training patches)")
    vz.plot_feature_distributions(base, cfg.GLCM_COLS, rdir / "plots" / "glcm_feature_distributions.png", "GLCM texture features (training patches)")
    metrics = pd.read_csv(rdir / "metrics" / "all_metrics.csv")
    preds = pd.read_csv(rdir / "metrics" / "predictions.csv", dtype={"source_image": str})
    t = preds[preds.split == "test"]
    cms = {e: __import__("sklearn.metrics", fromlist=["x"]).confusion_matrix(d.y_true, d.y_pred, labels=[0, 1]) for e, d in t.groupby("experiment", sort=False)}
    vz.plot_confusion_matrices(cms, rdir / "plots" / "confusion_matrices_test.png")
    vz.plot_curves({e: d for e, d in preds.groupby("experiment", sort=False)}, rdir / "plots" / "roc_test.png", rdir / "plots" / "pr_test.png")
    vz.plot_comparison_bars(metrics, rdir / "plots" / "comparison_test.png")
    vz.plot_before_after(metrics, rdir / "plots" / "before_after_mining.png")
    sel_path = rdir / "hard_negatives" / "selected_hard_negatives.csv"
    if sel_path.exists():
        sel = pd.read_csv(sel_path)
        if len(sel):
            vz.plot_patch_grid(sel.head(64), cfg.ROOT, rdir / "hard_negatives" / "selected_hard_negatives.png",
                               "Mined hard negatives (top false positives; title = SVM score). REVIEW BY EYE.", n=64, subtitle_col="score")
    meta = pd.read_csv(cfg.patch_dir(seed) / "patch_metadata.csv", dtype={"source_image": str})
    sus = meta[(meta.class_label == 0) & meta.suspect_unannotated]
    if len(sus):
        vz.plot_patch_grid(sus, cfg.ROOT, rdir / "hard_negatives" / "suspect_possible_unannotated_vessels.png",
                           "Negatives flagged as POSSIBLE unannotated vessels (excluded from mining)", n=64)


def stage_summary(seeds):
    rows = []
    for s in seeds:
        p = cfg.results_dir(s) / "metrics" / "all_metrics.csv"
        if p.exists():
            rows.append(pd.read_csv(p).assign(seed=s))
    if not rows:
        return
    allm = pd.concat(rows); (cfg.RESULTS_ROOT / "metrics").mkdir(parents=True, exist_ok=True)
    allm.to_csv(cfg.RESULTS_ROOT / "metrics" / "all_seeds_all_metrics.csv", index=False)
    t = allm[allm.split == "test"]
    cols = ["precision", "recall", "f1", "fpr", "accuracy", "roc_auc"]
    summ = t.groupby("experiment")[cols].agg(["mean", "std"]).round(4)
    summ.to_csv(cfg.RESULTS_ROOT / "metrics" / "final_comparison_mean_std_over_seeds.csv")
    print(f"\nTEST-set results, mean/std over seeds {sorted(t.seed.unique())}\n", summ.to_string())
    piv = t.pivot(index="seed", columns="experiment", values=["precision", "fpr", "recall"])
    if ("precision", "exp4_fusion_rbf_hnm") in piv.columns:
        d = pd.DataFrame({m: piv[(m, "exp4_fusion_rbf_hnm")] - piv[(m, "exp2_fusion_rbf")] for m in ("precision", "fpr", "recall")})
        d.to_csv(cfg.RESULTS_ROOT / "metrics" / "exp4_minus_exp2_per_seed.csv")
        print("\nExp4 - Exp2 per seed (precision/recall: + is better, fpr: - is better)\n", d.round(4).to_string())
    if ("precision", "exp5_pca_rbf") in piv.columns:
        d5 = pd.DataFrame({m: piv[(m, "exp5_pca_rbf")] - piv[(m, "exp2_fusion_rbf")] for m in ("precision", "fpr", "recall")})
        d5.to_csv(cfg.RESULTS_ROOT / "metrics" / "exp5_minus_exp2_per_seed.csv")
        print("\nExp5 - Exp2 per seed (precision/recall: + is better, fpr: - is better)\n", d5.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["inspect", "patches", "features", "train", "plots", "summary", "all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg.SEEDS)
    ap.add_argument("--raw-dir", default=str(cfg.RAW_DIR))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    st = a.stage
    if st in ("inspect", "all"):
        stage_inspect(a.raw_dir)
    for s in a.seeds:
        if st in ("patches", "all"): stage_patches(a.raw_dir, s)
        if st in ("features", "all"): stage_features(s)
        if st in ("train", "all"): stage_train(s)
        if st in ("plots", "all"): stage_plots(s)
    if st in ("summary", "all"):
        stage_summary(a.seeds)
