from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "row"

MODELS_DIR = DATA_DIR / "models"

LATEST_MODEL_PATH = MODELS_DIR / "models_latest.pkl"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
