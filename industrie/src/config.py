"""Configuration centrale pour le pipeline YOLO from-scratch sur MVTec AD (bottle)."""

from pathlib import Path

# Chemins principaux
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MVTEC_BOTTLE_DIR = PROJECT_ROOT / "bottle"
DATASETS_DIR = PROJECT_ROOT / "datasets"
DEFECT_SEG_DIR = DATASETS_DIR / "defect_seg"
PRODUCT_DET_DIR = DATASETS_DIR / "product_det"
RUNS_DIR = PROJECT_ROOT / "runs"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Classes de défauts (Stage 2 : YOLO-Seg)
DEFECT_CLASSES = ["broken_large", "broken_small", "contamination"]
DEFECT_CLASS_TO_ID = {name: idx for idx, name in enumerate(DEFECT_CLASSES)}

# Classe produit (Stage 1 : YOLO-Detect)
PRODUCT_CLASSES = ["bottle"]

# Reproductibilité et ratios de split
RANDOM_SEED = 42
# Split stratifié appliqué uniquement aux images défectueuses de MVTec test/
DEFECT_SPLIT_RATIOS = {
    "train": 0.55,
    "val": 0.20,
    "test": 0.25,
}
# Répartition des 209 images train/good (test/good reste intégralement en test)
GOOD_VAL_COUNT = 25

# Paramètres de génération synthétique (uniquement à partir du split train)
SYNTHETIC_DEFECTS_PER_CLASS_TRAIN = 220  # ~660 images défectueuses synthétiques au total
SYNTHETIC_GOOD_AUG_TRAIN = 220           # images saines augmentées pour équilibrer
PRODUCT_DET_TRAIN_SCENES = 600           # scènes synthétiques multi-bouteilles (train)
PRODUCT_DET_VAL_SCENES = 120             # scènes synthétiques multi-bouteilles (val)

# Paramètres d'extraction masque bouteille (MVTec fond blanc)
BG_WHITE_THRESHOLD = 242
MIN_BOTTLE_AREA_RATIO = 0.15

# Paramètres d'entraînement YOLO from scratch (aucun poids pré-entraîné)
DEFAULT_IMG_SIZE = 640
DEFAULT_PRODUCT_EPOCHS = 100
DEFAULT_DEFECT_EPOCHS = 180
DEFAULT_BATCH_SIZE = 16

# Paramètres d'inférence image
PRODUCT_CONF_THRESH = 0.45
DEFECT_CONF_THRESH = 0.30
DEFECT_IOU_THRESH = 0.45
ROI_PADDING_RATIO = 0.12
