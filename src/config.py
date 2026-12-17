from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "features_30_sec.csv"
RESULTS_DIR = ROOT / "results"

TARGET = "label"
DROP_COLUMNS = ["filename", "length"]
RANDOM_SEED = 42

TRAIN_SIZE = 0.70
TEST_SIZE = 0.15

# Parameter grids tuned on the validation set.
KMEANS_COMPONENTS = [5, 10, 15, 20, 30, 40]
KMEANS_K = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
DBSCAN_COMPONENTS = [2, 3, 5, 8, 10, 15, 20]
DBSCAN_EPS = [round(0.1 * i, 1) for i in range(4, 61)]
DBSCAN_MIN_SAMPLES = [3, 4, 5, 7, 10]
