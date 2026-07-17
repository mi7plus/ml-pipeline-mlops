"""Static facts about the data: paths, schema, and cleaning bounds.

Tunables (months, hyperparameters, promotion thresholds) live in params.yaml, which
DVC hashes. The split is deliberate: nothing here is an experiment knob.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "metrics"

TLC_BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"

MLFLOW_EXPERIMENT = "taxi-duration"
REGISTERED_MODEL = "taxi-duration-xgb"
CHAMPION_ALIAS = "champion"

# Every run ships a sample of its training distribution, so the drift monitor compares
# live traffic against what *that model* saw rather than against whatever data/raw holds
# today. 20k rows is ample for a stable PSI and small enough to fetch on every check.
REFERENCE_ARTIFACT_DIR = "reference"
REFERENCE_SAMPLE_ROWS = 20_000

TARGET = "duration_min"

# Only columns knowable when the ride is requested. Everything fare-related
# (fare_amount, tip_amount, total_amount, payment_type, ...) is settled after the
# trip ends, so it would leak the target and is deliberately excluded.
# trip_distance stands in for the planned route distance a dispatcher would have
# at quote time.
NUMERIC_FEATURES = ["trip_distance", "passenger_count"]
CATEGORICAL_FEATURES = ["PULocationID", "DOLocationID", "pickup_hour", "pickup_weekday"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RAW_COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_distance",
    "passenger_count",
    "PULocationID",
    "DOLocationID",
]

# Bounds that drop GPS glitches, meters left running, and logging errors. Trips
# outside these are data faults rather than rare-but-real rides.
MIN_DURATION_MIN = 1.0
MAX_DURATION_MIN = 120.0
MIN_DISTANCE_MI = 0.1
MAX_DISTANCE_MI = 100.0
