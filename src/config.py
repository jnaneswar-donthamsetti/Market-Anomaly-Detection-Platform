
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATASET = RAW_DATA_DIR / "market_trades.csv"

RANDOM_STATE = 42
TOTAL_RECORDS = 10000

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATASET = RAW_DATA_DIR / "market_trades.csv"

RANDOM_STATE = 42
TOTAL_RECORDS = 10000
