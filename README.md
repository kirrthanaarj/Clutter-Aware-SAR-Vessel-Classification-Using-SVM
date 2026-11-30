# Clutter-Aware Maritime Vessel Classification in SAR Imagery Using SVMs

Patch-level (NOT object detection) binary classifier: **1 = vessel patch, 0 = non-vessel patch**, built from SSDD.
Primary model: scikit-learn `SVC`. No deep learning, no GPU.

> **Status of this code.** The pipeline was smoke-tested only on a *synthetic* toy dataset (`tools/make_synthetic_data.py`)
> to catch bugs. It has **not** been run on SSDD, and this README contains **no experimental results**. Every number you report
> must come from your own run. Read `data/processed/dataset_report.txt` first; if the dataset differs from what the code expects, fix the loader before continuing.

## 1. Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
## 2. Get the data
Download the SSDD zip from the Drive link (or clone https://github.com/TianwenZhang0825/Official-SSDD), unzip into `data/raw/`
(any sub-folder layout is fine; images and XML files are found recursively and paired by file stem).
Official-SSDD contains several annotation variants with identical file names (BBox / RBox / segmentation masks). The loader prefers
`JPEGImages` + `BBox`/`Annotations` copies and **reports duplicates**; check the report to confirm it chose what you intended.

## 3. Run
```bash
python main.py --stage inspect                 # 1) READ data/processed/dataset_report.txt before anything else
python main.py --stage all --seeds 42          # one full run (fast check)
python main.py --stage all --seeds 42 43 44    # final: 3 seeds + summary tables
```
Stages can be run separately: `inspect | patches | features | train | plots | summary`.
Outputs: `data/patches/seed_N/`, `data/features/seed_N/*.csv`, `results/seed_N/{models,metrics,plots,hard_negatives}`,
and across seeds `results/metrics/final_comparison_mean_std_over_seeds.csv`.

**Manual verification step for hard negatives (do this!).** After `train`, open
`results/seed_N/hard_negatives/selected_hard_negatives.png` and `suspect_possible_unannotated_vessels.png`. If any shown patch really contains a
ship, put its patch_id (one per line) in `results/seed_N/hard_negatives/manual_exclude_ids.txt` and re-run `--stage train`. Report how many you removed.

## 4. Methodology (for your review)
**Why SAR is hard.** Radar returns coherent echoes, so images carry multiplicative *speckle*; the sea gives *clutter*; land, harbours and
sidelobes give bright returns that look like ships. Ships are small bright blobs, so brightness alone is ambiguous: that is the problem the project studies.

**Leakage control.** (1) The *image* split (70/15/15, seeded) happens before any patch is cut; `split_csv` stores it.
(2) `assert_no_group_overlap` checks train/val/test share no source image. (3) `StandardScaler` is inside the `Pipeline`, so it is refit on each CV training fold.
(4) Tuning uses `StratifiedGroupKFold` with `groups = source_image`. (5) Final model choice uses validation only; test is touched once for reporting.
(6) Negative-window size statistics and the suspect-blob size range come from **training images only**. (7) The hard-negative pool exists only for training images (asserted in code).
(8) Feature columns are explicit lists; IDs, paths and labels are never inputs.

**Patches.** Positive: square window centred on the box, side = 2 × max(w, h) (≥ 32 px), shifted to stay inside the image, verified to contain the whole box, resized to 64×64.
Negative: windows whose side is drawn from the *training positive window-size distribution* (so "how much was resized" doesn't reveal the class), with ≥ 8 px gap to every annotated box.
Half are centred on bright pixels (top 2 %) → confusing background; half are random. A blob heuristic flags negatives that might contain an **unannotated ship**; these are excluded from mining and shown for manual review.
Honest caveat: this verification is a heuristic plus human inspection, not ground truth.

**Features** (8-bit patch). Statistical: mean, std, variance, min, max (brightness level and spread; ships raise max/std against smoother sea).
GLCM (scikit-image): grey levels quantised by a **fixed** map 256→32 (`floor(v·32/256)`), distances {1,2}, angles {0°,45°,90°,135°}, symmetric + normalised, each property averaged over the 8 matrices.
- *Contrast* Σ(i−j)²P: large when neighbouring pixels differ strongly (speckle, edges of bright targets).
- *Homogeneity* ΣP/(1+(i−j)²): large for smooth regions (calm sea).
- *Energy* √ΣP²: large when few grey-level pairs dominate (uniform texture).
- *Entropy* −ΣP log₂P: large when pairs are spread out (random, busy clutter).
Note: variance = std², so the pair is perfectly redundant; kept because the brief requires it (harmless for SVM after scaling).

**Soft-margin SVM.** minimise ½‖w‖² + CΣξᵢ s.t. yᵢ(wᵀφ(xᵢ)+b) ≥ 1−ξᵢ, ξᵢ ≥ 0.
*w* is the normal of the separating hyperplane in feature space φ (RBF: implicit infinite-dimensional space via the kernel K(x,x′)=exp(−γ‖x−x′‖²)); *b* shifts it;
margin width = 2/‖w‖ (minimising ‖w‖ maximises the margin); ξᵢ measures how far sample i violates the margin (0 = correct and outside margin, >1 = misclassified);
**C** trades margin width against violations (small C → wide, tolerant margin; large C → fewer training errors, risk of over-fitting); **γ** sets how local the RBF is (large γ → wiggly boundary).
`src/optimization.py::soft_margin_objective` recomputes ‖w‖², Σξ, the margin and the primal objective from each fitted model, saved in `run_info.json`.
Tuning: grid C×γ (16 RBF / 4 linear configs) with grouped 5-fold CV (F1) → top-5 re-fitted on train → best **validation** F1 chosen (same rule for every experiment).

**Experiments.** 1 stat/RBF · 2 stat+GLCM/RBF · 3 stat+GLCM/linear · 4 stat+GLCM/RBF + hard-negative mining (proposed).

**Hard-negative mining (1 round).** Start from the tuned Exp 2 model → score all training-image pool patches (all known background) → keep those predicted "vessel"
(excluding suspects and manual exclusions, capped at `HN_MAX_ADD`, highest score first) → add to train as class 0 → re-tune and retrain → evaluate on untouched val/test.
Counts are in `run_info.json`. Mining is an established technique (e.g. Dalal & Triggs, HOG+SVM); the project tests whether it helps *here*, it is not a novel method.

**Evaluation.** Accuracy, precision, recall, F1, FPR, confusion matrix, ROC-AUC, average precision on the identical test patches for all experiments.
ROC/PR use SVM decision scores. Stability: 3 seeds (different splits *and* patches) + an **image-level paired bootstrap** (Exp 4 − Exp 2, 95 % interval) in `bootstrap_exp4_minus_exp2.csv`.
Claim improvement only if the interval excludes 0 and the seeds agree; otherwise say "no reliable difference".
Optional control: set `RUN_RANDOM_NEGATIVE_CONTROL = True` in `config.py` to add the *same number* of random (non-mined) pool negatives, separating "more negatives" from "hard negatives".

## 5. Limitations (write these in your report)
- Patch classification with pre-located candidates is much easier than detection; results do **not** show detection performance.
- Class balance (1:1 by default, `NEG_PER_POS`) is artificial; real scenes have far more background, so real-world precision would be lower. Try ratios such as 3:1 for val/test as a sensitivity study.
- SSDD images are crops of larger scenes and no scene metadata is read; crops from one scene may land in different splits (residual leakage that image-level splitting cannot detect).
- Negatives may still contain unannotated vessels; the heuristic is imperfect. JPEG compression and 8-bit scaling alter the original SAR radiometry.
- Handcrafted global features (9 numbers) discard spatial shape; small test set → wide confidence intervals.
- Future work: HOG/LBP features, multi-round mining, inshore/offshore stratification, sliding-window detection with mined negatives, probability calibration, a CNN baseline as *comparison only*.
