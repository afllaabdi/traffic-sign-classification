import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(BASE / "models")))
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(MODELS_DIR / "custom_cnn_original.keras"))
)


def _optional_float_env(name):
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    return float(value)


THRESHOLD_OVERRIDE = _optional_float_env("UNKNOWN_THRESHOLD")
MARGIN_THRESHOLD_OVERRIDE = _optional_float_env("UNKNOWN_MARGIN_THRESHOLD")
THRESHOLD = THRESHOLD_OVERRIDE if THRESHOLD_OVERRIDE is not None else 70.0
MARGIN_THRESHOLD = (
    MARGIN_THRESHOLD_OVERRIDE if MARGIN_THRESHOLD_OVERRIDE is not None else 10.0
)
OOD_DISTANCE_SCALE = float(os.getenv("OOD_DISTANCE_SCALE", "1.0"))
OOD_CALIBRATION_DIR = Path(os.getenv("OOD_CALIBRATION_DIR", str(MODELS_DIR)))
IMAGENET_FILTER_THRESHOLD = float(os.getenv("IMAGENET_FILTER_THRESHOLD", "0.60"))
CLASSES = ["Speed Limit 30 km/h", "Speed Limit 50 km/h", "Yield"]
IMG_SIZE = (96, 96)
IMG_RESAMPLE = "LANCZOS"
