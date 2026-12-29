from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "cars_features.csv"

# Reproducibility and split
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Columns
TARGET = "log_price"
PRICE_COL = "price_usd"
NUMERIC_FEATURES = ["car_age", "mileage_kilometers", "volume_cm3", "mileage_per_year"]
CATEGORICAL_FEATURES = ["make", "model", "condition", "fuel_type", "color", "transmission", "drive_unit", "segment"]  
