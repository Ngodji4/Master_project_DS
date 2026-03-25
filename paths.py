from pathlib import Path


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

DR_RAW_DIR = RAW_DIR / "diabetic_retinopathy_224"
DR_IMAGES_DIR = DR_RAW_DIR
DR_METADATA_CSV = DR_RAW_DIR / "train.csv"

DR_FULL_CSV = PROCESSED_DIR / "dr_full.csv"
DR_TRAIN_CSV = PROCESSED_DIR / "dr_train.csv"
DR_VAL_CSV = PROCESSED_DIR / "dr_val.csv"
DR_TEST_CSV = PROCESSED_DIR / "dr_test.csv"

RAW_IMAGES_DIR = RAW_DIR / "images"
RAW_METADATA_DIR = RAW_DIR / "ava_metadata_original_files"

AVA_CLEAN_CSV = PROCESSED_DIR / "ava_clean.csv"
AVA_TRAIN_CSV = PROCESSED_DIR / "ava_train.csv"
AVA_VAL_CSV = PROCESSED_DIR / "ava_val.csv"
AVA_TEST_CSV = PROCESSED_DIR / "ava_test.csv"

OUTPUTS_DIR = ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
LOGS_DIR = OUTPUTS_DIR / "logs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"
EMBEDDINGS_DIR = OUTPUTS_DIR / "embeddings"

REPORT_ASSETS_DIR = ROOT / "report_assets"
REPORT_TABLES_DIR = REPORT_ASSETS_DIR / "tables"
REPORT_FIGURES_DIR = REPORT_ASSETS_DIR / "figures"


def ensure_project_dirs() -> None:
    directories = [
        DR_RAW_DIR,
        RAW_IMAGES_DIR,
        RAW_METADATA_DIR,
        PROCESSED_DIR,
        SPLITS_DIR,
        CHECKPOINTS_DIR,
        LOGS_DIR,
        PREDICTIONS_DIR,
        METRICS_DIR,
        FIGURES_DIR,
        EMBEDDINGS_DIR,
        REPORT_TABLES_DIR,
        REPORT_FIGURES_DIR,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
