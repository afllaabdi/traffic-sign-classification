from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import (
    CLASSES,
    MARGIN_THRESHOLD_OVERRIDE,
    MODELS_DIR,
    OOD_CALIBRATION_DIR,
    OOD_DISTANCE_SCALE,
    THRESHOLD_OVERRIDE,
)
from app.ood import HybridOODDetector, preprocess_pil

PREPROCESSING_RGB_96_LANCZOS_DIV255 = "rgb_96x96_lanczos_div255"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    architecture: str
    scenario: str
    filename: str
    test_accuracy: float
    preprocessing: str = PREPROCESSING_RGB_96_LANCZOS_DIV255


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="custom_cnn_original",
        name="Custom CNN Original",
        architecture="Custom CNN",
        scenario="Original",
        filename="custom_cnn_original.keras",
        test_accuracy=99.89949748743719,
    ),
    ModelSpec(
        model_id="custom_cnn_augmented",
        name="Custom CNN Augmented",
        architecture="Custom CNN",
        scenario="Augmented",
        filename="custom_cnn_augmented.keras",
        test_accuracy=99.79899497487436,
    ),
    ModelSpec(
        model_id="mobilenetv2_original",
        name="MobileNetV2 Original",
        architecture="MobileNetV2",
        scenario="Original",
        filename="mobilenetv2_original.keras",
        test_accuracy=97.28643216080401,
    ),
    ModelSpec(
        model_id="mobilenetv2_augmented",
        name="MobileNetV2 Augmented",
        architecture="MobileNetV2",
        scenario="Augmented",
        filename="mobilenetv2_augmented.keras",
        test_accuracy=97.38693467336684,
    ),
)

MODEL_BY_ID = {spec.model_id: spec for spec in MODEL_SPECS}
MODEL_IDS = tuple(MODEL_BY_ID)
DEFAULT_MODEL_ID = "custom_cnn_original"


def preprocess_for_spec(image, spec: ModelSpec):
    if spec.preprocessing != PREPROCESSING_RGB_96_LANCZOS_DIV255:
        raise ValueError(
            f"Preprocessing tidak dikenal untuk model '{spec.model_id}': "
            f"{spec.preprocessing}."
        )
    return preprocess_pil(image)


class ModelRegistry:
    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        calibration_dir: Path = OOD_CALIBRATION_DIR,
        classes: list[str] | None = None,
        confidence_threshold: float | None = THRESHOLD_OVERRIDE,
        margin_threshold: float | None = MARGIN_THRESHOLD_OVERRIDE,
        distance_scale: float = OOD_DISTANCE_SCALE,
    ):
        self.models_dir = Path(models_dir)
        self.calibration_dir = Path(calibration_dir)
        self.classes = list(classes or CLASSES)
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold
        self.distance_scale = float(distance_scale)
        self._detectors: dict[str, HybridOODDetector] = {}
        self._lock = threading.Lock()

    def get_spec(self, model_id: str | None) -> ModelSpec:
        key = (model_id or DEFAULT_MODEL_ID).strip()
        spec = MODEL_BY_ID.get(key)
        if spec is None:
            allowed = ", ".join(MODEL_IDS)
            raise ValueError(
                f"model_id tidak valid: '{model_id}'. Pilihan yang tersedia: {allowed}."
            )
        return spec

    def model_path_for(self, spec: ModelSpec) -> Path:
        return self.models_dir / spec.filename

    def calibration_path_for(self, spec: ModelSpec) -> Path:
        return self.calibration_dir / f"ood_calibration_{Path(spec.filename).stem}.json"

    def describe(self, spec: ModelSpec) -> dict[str, Any]:
        model_path = self.model_path_for(spec)
        calibration_path = self.calibration_path_for(spec)
        return {
            "model_id": spec.model_id,
            "name": spec.name,
            "architecture": spec.architecture,
            "scenario": spec.scenario,
            "accuracy": round(spec.test_accuracy, 2),
            "filename": spec.filename,
            "available": model_path.is_file(),
            "ood_calibration_available": calibration_path.is_file(),
            "ood_calibration": calibration_path.name,
        }

    def list_models(self) -> list[dict[str, Any]]:
        return [self.describe(spec) for spec in MODEL_SPECS]

    def get_detector(self, model_id: str | None) -> HybridOODDetector:
        spec = self.get_spec(model_id)
        detector = self._detectors.get(spec.model_id)
        if detector is not None:
            return detector
        with self._lock:
            detector = self._detectors.get(spec.model_id)
            if detector is not None:
                return detector
            model_path = self.model_path_for(spec)
            calibration_path = self.calibration_path_for(spec)
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Model '{spec.name}' tidak ditemukan: {model_path}. "
                    "Pastikan file .keras tersedia di folder models."
                )
            if not calibration_path.is_file():
                raise FileNotFoundError(
                    f"Kalibrasi OOD untuk model '{spec.name}' tidak tersedia: "
                    f"{calibration_path.name}. OOD Detection tidak aktif untuk model ini; "
                    "jalankan scripts/calibrate_ood.py untuk model tersebut."
                )
            detector = HybridOODDetector(
                model_path=model_path,
                calibration_path=calibration_path,
                classes=self.classes,
                confidence_threshold=self.confidence_threshold,
                margin_threshold=self.margin_threshold,
                distance_scale=self.distance_scale,
            )
            self._detectors[spec.model_id] = detector
            return detector


_registry: ModelRegistry | None = None
_registry_lock = threading.Lock()


def get_model_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                _registry = ModelRegistry()
    return _registry
