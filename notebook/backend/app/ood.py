import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import IMG_SIZE


def preprocess_pil(image):
    image = image.convert("RGB").resize(IMG_SIZE, Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0


def load_image(path):
    with Image.open(path) as image:
        return preprocess_pil(image)


def _import_tf():
    import tensorflow as tf

    return tf


def _custom_objects():
    try:
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        return {"preprocess_input": preprocess_input}
    except Exception:
        return {}


def load_model_compatible(model_path):
    tf = _import_tf()
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")
    try:
        return tf.keras.models.load_model(
            model_path, compile=False, custom_objects=_custom_objects()
        )
    except Exception:
        return tf.keras.models.load_model(model_path, compile=False)


def select_feature_layer(model):
    """Pilih layer feature map 4D terakhir sebelum classifier (runtime-safe)."""
    candidate = None
    for layer in model.layers:
        if layer.__class__.__name__ == "InputLayer":
            continue
        try:
            shape = tuple(layer.output.shape)
        except Exception:
            continue
        if len(shape) == 4:
            candidate = layer
    if candidate is not None:
        return candidate.name, "global_max"

    dense_layers = [
        layer for layer in model.layers if layer.__class__.__name__ == "Dense"
    ]
    if len(dense_layers) >= 2:
        return dense_layers[-2].name, "vector"
    raise ValueError("Tidak dapat menemukan layer fitur sebelum layer output.")


def pool_features(arr):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 4:
        return arr.max(axis=(1, 2))
    if arr.ndim == 3:
        return arr.max(axis=1)
    return arr.reshape(arr.shape[0], -1)


class ModelBundle:
    """Wrapper inference bersama untuk confidence dan representasi fitur."""

    def __init__(self, model_path, feature_layer=None, feature_pooling=None):
        self._tf = _import_tf()
        self.model_path = Path(model_path)
        self.model = load_model_compatible(self.model_path)
        auto_layer, auto_pooling = select_feature_layer(self.model)
        self.feature_layer = feature_layer or auto_layer
        self.feature_pooling = feature_pooling or auto_pooling
        self.model.get_layer(self.feature_layer)

    def _forward_features(self, x):
        tensor = self._tf.convert_to_tensor(x)
        for layer in self.model.layers:
            if layer.__class__.__name__ == "InputLayer":
                continue
            tensor = layer(tensor, training=False)
            if layer.name == self.feature_layer:
                break
        return tensor.numpy()

    def infer(self, x, batch_size=128):
        probs = self.model.predict(x, batch_size=batch_size, verbose=0)
        feature_parts = []
        for start in range(0, len(x), batch_size):
            batch = x[start : start + batch_size]
            feature_parts.append(self._forward_features(batch))
        features = np.concatenate(feature_parts, axis=0)
        return (
            np.asarray(probs, dtype=np.float32),
            pool_features(features),
        )

    def infer_paths(self, paths, batch_size=128):
        probs_parts = []
        features_parts = []
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            batch = np.stack([load_image(path) for path in chunk])
            probs, features = self.infer(batch, batch_size=batch_size)
            probs_parts.append(probs)
            features_parts.append(features)
        if not probs_parts:
            raise ValueError("Daftar gambar kosong.")
        return np.concatenate(probs_parts, axis=0), np.concatenate(
            features_parts, axis=0
        )


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calibration_path_for(model_path, calibration_dir):
    model_path = Path(model_path)
    calibration_dir = Path(calibration_dir)
    exact = calibration_dir / f"ood_calibration_{model_path.stem}.json"
    if exact.is_file():
        return exact
    return calibration_dir / "ood_calibration.json"


class OODCalibration:
    def __init__(self, data, path):
        self.path = Path(path)
        self.data = data
        self.model_file = data["model_file"]
        self.model_sha256 = data.get("model_sha256")
        self.feature_layer = data["feature_layer"]
        self.feature_pooling = data.get("feature_pooling", "global_max")
        self.classes = list(data["classes"])
        self.centroids = np.asarray(data["centroids"], dtype=np.float64)
        self.distance_thresholds = np.asarray(
            data["distance_thresholds"], dtype=np.float64
        )
        self.distance_percentile = float(data.get("distance_threshold_percentile", 95.0))
        self.confidence_threshold = float(data.get("confidence_threshold", 70.0))
        self.margin_threshold = float(data.get("margin_threshold", 10.0))
        self.calibration_data = data.get("calibration_data", {})

    @classmethod
    def load(cls, path, model_path=None):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"File kalibrasi OOD tidak ditemukan: {path}. "
                "Jalankan scripts/calibrate_ood.py terlebih dahulu."
            )
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if model_path is not None:
            model_path = Path(model_path)
            if data.get("model_file") != model_path.name:
                raise ValueError(
                    f"Kalibrasi {path.name} dibuat untuk model "
                    f"'{data.get('model_file')}', bukan '{model_path.name}'."
                )
            expected_sha256 = data.get("model_sha256")
            if expected_sha256:
                actual_sha256 = file_sha256(model_path)
                if actual_sha256 != expected_sha256:
                    raise ValueError(
                        f"Kalibrasi {path.name} tidak cocok dengan isi model "
                        f"'{model_path.name}' (SHA256 berbeda)."
                    )
        return cls(data, path)


class HybridOODDetector:
    def __init__(
        self,
        model_path,
        calibration_path,
        classes,
        confidence_threshold=None,
        margin_threshold=None,
        distance_scale=1.0,
    ):
        self.model_path = Path(model_path)
        self.calibration_path = Path(calibration_path)
        self.classes = list(classes)
        self.confidence_threshold_override = confidence_threshold
        self.margin_threshold_override = margin_threshold
        self.distance_scale = float(distance_scale)
        self._bundle = None
        self._calibration = None

    def load(self):
        if self._calibration is None:
            calibration = OODCalibration.load(
                self.calibration_path, self.model_path
            )
            if calibration.classes != self.classes:
                raise ValueError(
                    f"Kelas pada kalibrasi {self.calibration_path.name} tidak "
                    f"sesuai dengan kelas aplikasi: {calibration.classes}."
                )
            self._calibration = calibration
        if self._bundle is None:
            self._bundle = ModelBundle(
                self.model_path,
                feature_layer=self._calibration.feature_layer,
                feature_pooling=self._calibration.feature_pooling,
            )
        return self._bundle, self._calibration

    def _thresholds(self, calibration):
        confidence_threshold = (
            float(self.confidence_threshold_override)
            if self.confidence_threshold_override is not None
            else calibration.confidence_threshold
        )
        margin_threshold = (
            float(self.margin_threshold_override)
            if self.margin_threshold_override is not None
            else calibration.margin_threshold
        )
        distance_thresholds = calibration.distance_thresholds * self.distance_scale
        return confidence_threshold, margin_threshold, distance_thresholds

    def analyze_batch(self, x):
        bundle, calibration = self.load()
        probs, features = bundle.infer(x)
        conf_threshold, margin_threshold, distance_thresholds = self._thresholds(
            calibration
        )
        results = []
        for i in range(len(probs)):
            prob = probs[i]
            feature = features[i]
            sorted_prob = np.sort(prob)
            idx = int(np.argmax(prob))
            confidence = float(sorted_prob[-1] * 100.0)
            margin = float((sorted_prob[-1] - sorted_prob[-2]) * 100.0)
            distance = float(
                np.linalg.norm(feature - calibration.centroids[idx])
            )
            distance_threshold = float(distance_thresholds[idx])

            reasons = []
            if confidence < conf_threshold:
                reasons.append("Confidence below threshold")
            if margin < margin_threshold:
                reasons.append("Probability margin below threshold")
            if distance > distance_threshold:
                reasons.append("Feature distance exceeds threshold")
            recognized = len(reasons) == 0
            results.append(
                {
                    "predicted_index": idx,
                    "probabilities": prob,
                    "confidence_score": round(confidence, 2),
                    "probability_margin": round(margin, 2),
                    "feature_distance": round(distance, 4),
                    "confidence_threshold": conf_threshold,
                    "margin_threshold": margin_threshold,
                    "feature_distance_threshold": round(distance_threshold, 4),
                    "feature_layer": calibration.feature_layer,
                    "recognized": recognized,
                    "rejection_reasons": reasons,
                    "rejection_reason": "; ".join(reasons) if reasons else None,
                }
            )
        return results

    def analyze_single(self, x):
        return self.analyze_batch(x)[0]
