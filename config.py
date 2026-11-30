"""Central configuration. Every tunable number in the project lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PATCH_ROOT = ROOT / "data" / "patches"
FEATURE_ROOT = ROOT / "data" / "features"
RESULTS_ROOT = ROOT / "results"

# ---- reproducibility -------------------------------------------------------
SEEDS = [42, 43, 44]          # one full pipeline run (split+patches+models) per seed
PRIMARY_SEED = 42

# ---- image-level split (done BEFORE any patch is cut) ----------------------
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# ---- patch extraction ------------------------------------------------------
PATCH_SIZE = 64               # final patch is PATCH_SIZE x PATCH_SIZE, uint8
CONTEXT_FACTOR = 2.0          # window side = CONTEXT_FACTOR * max(box_w, box_h)
MIN_WINDOW = 32               # smallest crop side (original pixels)
# negatives per positive, per split (1.0 = balanced classes)
NEG_PER_POS = {"train": 1.0, "val": 1.0, "test": 1.0}
BRIGHT_NEG_FRACTION = 0.5     # share of negatives centred on bright (clutter-like) pixels
BRIGHT_PERCENTILE = 98        # "bright" = top 2 % of (blurred) pixels of that image
NEG_MARGIN = 8                # px gap kept between a negative window and any annotated box
NEG_MAX_TRIES = 60            # sampling attempts per requested negative
NEG_MAX_IOU = 0.30            # negatives of one image may overlap each other at most this much
# extra training-only background patches searched for hard negatives
HN_POOL_PER_POS = 3.0
HN_POOL_BRIGHT_FRACTION = 0.5
# "possible unannotated vessel" heuristic (see patch_extraction.is_suspect)
SUSPECT_K_SIGMA = 4.0         # blob threshold = image mean + k * image std
SUSPECT_AREA_LO_PCT, SUSPECT_AREA_HI_PCT = 5, 95   # annotated ship area percentiles (train)

# ---- features --------------------------------------------------------------
GLCM_LEVELS = 32              # grey levels after fixed linear quantisation (256 -> 32)
GLCM_DISTANCES = [1, 2]
GLCM_ANGLES_DEG = [0, 45, 90, 135]
STAT_COLS = ["mean", "std", "var", "min", "max"]
GLCM_COLS = ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_entropy"]
ID_COLS = ["patch_id", "source_image", "class_label", "sample_type", "image_split"]

# ---- SVM / tuning ----------------------------------------------------------
CV_FOLDS = 5                  # StratifiedGroupKFold, groups = source image
GRID_RBF = {"svm__C": [1, 10, 100, 1000], "svm__gamma": [0.01, 0.1, 1, 10]}
GRID_LINEAR = {"svm__C": [0.01, 0.1, 1, 10]}
CV_SCORING = "f1"             # metric used to shortlist configurations in grouped CV
TOP_K_VALIDATE = 5            # shortlisted configs re-fitted on train and ranked on validation
SELECTION_METRIC = "f1"       # validation metric that picks the final model (same for all experiments)
CLASS_WEIGHT = None           # keep None: class balance is controlled by sampling
N_JOBS = -1

PCA_COMPONENTS = 5             # Exp 5: PCA reduces the 9 fused features to this many components, then RBF SVM

# ---- hard-negative mining --------------------------------------------------
HN_MAX_ADD = 1000             # cap on hard negatives added to the training set
HN_EXCLUDE_SUSPECTS = True    # never add patches flagged as possible unannotated vessels
RUN_RANDOM_NEGATIVE_CONTROL = True   # optional control: add the same NUMBER of random pool patches


def patch_dir(seed): return PATCH_ROOT / f"seed_{seed}"
def feature_dir(seed): return FEATURE_ROOT / f"seed_{seed}"
def results_dir(seed): return RESULTS_ROOT / f"seed_{seed}"
def split_csv(seed): return PROCESSED_DIR / f"image_split_seed_{seed}.csv"
