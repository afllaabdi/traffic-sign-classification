import io

import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import CLASSES, THRESHOLD
from app.imagenet_filter import get_imagenet_filter
from app.model_registry import (
    DEFAULT_MODEL_ID,
    get_model_registry,
    preprocess_for_spec,
)

app = FastAPI(title="SIGNIFY API", version="1.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    registry = get_model_registry()
    spec = registry.get_spec(DEFAULT_MODEL_ID)
    info = registry.describe(spec)
    return {
        "status": "ok",
        "model_available": info["available"],
        "model": info["filename"],
        "ood_calibration_available": info["ood_calibration_available"],
        "ood_calibration": info["ood_calibration"],
        "default_model_id": DEFAULT_MODEL_ID,
        "available_models": [
            model["model_id"]
            for model in registry.list_models()
            if model["available"]
        ],
    }


@app.get("/api/models")
def models():
    registry = get_model_registry()
    return {
        "models": registry.list_models(),
        "default_model_id": DEFAULT_MODEL_ID,
    }


@app.get("/api/dataset")
def dataset():
    return {
        "images": 6630,
        "classes": 3,
        "size": "96x96 RGB",
        "splits": {"training": 4641, "validation": 994, "testing": 995},
        "class_distribution": [
            {"name": CLASSES[0], "training": 1554, "validation": 333, "testing": 333},
            {"name": CLASSES[1], "training": 1575, "validation": 337, "testing": 338},
            {"name": CLASSES[2], "training": 1512, "validation": 324, "testing": 324},
        ],
    }


@app.post("/api/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    model_id: str | None = Form(None),
):
    registry = get_model_registry()
    requested_model_id = (
        model_id or request.query_params.get("model_id") or DEFAULT_MODEL_ID
    )
    try:
        model_spec = registry.get_spec(requested_model_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(415, "Unggah file gambar PNG, JPG, atau WEBP.")
    raw = await file.read()
    if not raw or len(raw) > 10 * 1024 * 1024:
        raise HTTPException(400, "File kosong atau melebihi batas 10 MB.")
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File bukan gambar valid atau rusak.")

    calibration_path = registry.calibration_path_for(model_spec)
    model_fields = {
        "model_id": model_spec.model_id,
        "model_name": model_spec.name,
        "model_architecture": model_spec.architecture,
        "model_scenario": model_spec.scenario,
        "model_test_accuracy": round(model_spec.test_accuracy, 2),
        "ood_calibration": calibration_path.name,
        "ood_calibration_available": calibration_path.is_file(),
    }

    image_filter = get_imagenet_filter().analyze(img)
    filter_fields = {
        "image_filter_status": image_filter["status"],
        "image_filter_label": image_filter["label"],
        "image_filter_confidence": image_filter["confidence"],
        "image_filter_reason": image_filter["reason"],
    }
    if image_filter["status"] == "REJECTED":
        return {
            "success": True,
            "prediction": "Unknown / Tidak Dikenali",
            "predicted_class": "Unknown / Tidak Dikenali",
            "confidence": 0.0,
            "status": "UNKNOWN",
            "threshold": THRESHOLD,
            "probabilities": {c: 0.0 for c in CLASSES},
            "ood_analysis": None,
            "ood_status": "SKIPPED",
            "model_executed": False,
            "note": (
                "Ditolak oleh Google ImageNet Pre-Filter karena objek asing "
                "terdeteksi dengan confidence tinggi. Model yang dipilih dan Hybrid OOD "
                "tidak dijalankan."
            ),
            **model_fields,
            **filter_fields,
        }

    try:
        detector = registry.get_detector(model_spec.model_id)
        x = np.expand_dims(preprocess_for_spec(img, model_spec), axis=0)
        analysis = detector.analyze_single(x)
        probs = np.asarray(analysis["probabilities"], dtype=float)
        if len(probs) != len(CLASSES):
            raise RuntimeError("Model harus menghasilkan tepat tiga kelas.")
        idx = int(analysis["predicted_index"])
        recognized = bool(analysis["recognized"])
        return {
            "success": True,
            "prediction": CLASSES[idx] if recognized else "Unknown / Tidak Dikenali",
            "predicted_class": CLASSES[idx],
            "confidence": analysis["confidence_score"],
            "status": "RECOGNIZED" if recognized else "UNKNOWN",
            "threshold": analysis["confidence_threshold"],
            "probabilities": {
                c: round(float(v) * 100, 2) for c, v in zip(CLASSES, probs)
            },
            "ood_status": "PASSED" if recognized else "REJECTED",
            "model_executed": True,
            "ood_analysis": {
                "confidence_score": analysis["confidence_score"],
                "probability_margin": analysis["probability_margin"],
                "feature_distance": analysis["feature_distance"],
                "confidence_threshold": analysis["confidence_threshold"],
                "margin_threshold": analysis["margin_threshold"],
                "feature_distance_threshold": analysis[
                    "feature_distance_threshold"
                ],
                "feature_layer": analysis["feature_layer"],
                "rejection_reasons": analysis["rejection_reasons"],
                "rejection_reason": analysis["rejection_reason"],
            },
            "note": (
                "Hybrid OOD detection menggabungkan softmax confidence, "
                "probability margin, dan feature-space distance. "
                "Hasil bersifat probabilistik dan tidak menjamin deteksi sempurna."
            ),
            **model_fields,
            **filter_fields,
        }
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc))
    except ValueError as exc:
        raise HTTPException(503, str(exc))
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
