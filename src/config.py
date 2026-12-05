from pathlib import Path

RANDOM_STATE = 42
N_SPLITS = 5

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw"
RESULTS_DIR = ROOT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

TRAIN_FILE = DATA_DIR / "unsw_train.csv"
TEST_FILE = DATA_DIR / "unsw_test.csv"

ID_COL = "id"
TARGET_COL = "attack_cat"
LEAKY_COL = "label"
CAT_COLS = ["proto", "service", "state"]

PROTO_MIN_FREQ = 0.005

for directory in (TABLES_DIR, FIGURES_DIR):
    directory.mkdir(parents=True, exist_ok=True)