import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import (  # noqa: E402
    CLASSES,
    MARGIN_THRESHOLD,
    MODEL_PATH,
    OOD_CALIBRATION_DIR,
    THRESHOLD,
)
from app.ood import ModelBundle, file_sha256, load_image  # noqa: E402

CLASS_MAPPING = {1: 0, 2: 1, 13: 2}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def read_split(csv_path):
    paths = []
    labels = []
    with open(csv_path, "r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = row["image_path"]
            if not Path(path).is_file():
                raise FileNotFoundError(f"File gambar tidak ditemukan: {path}")
            paths.append(path)
            labels.append(CLASS_MAPPING[int(row["class_id"])])
    return paths, np.asarray(labels, dtype=np.int64)


def extract_split(bundle, paths, batch_size):
    all_probs = []
    all_features = []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start : start + batch_size]
        batch = np.stack([load_image(path) for path in chunk])
        probs, features = bundle.infer(batch, batch_size=batch_size)
        all_probs.append(probs)
        all_features.append(features)
    return np.concatenate(all_probs, axis=0), np.concatenate(all_features, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Kalibrasi Hybrid OOD SIGNIFY.")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument(
        "--train-csv", default=str(PROJECT_ROOT / "dataset" / "processed" / "train.csv")
    )
    parser.add_argument(
        "--validation-csv",
        default=str(PROJECT_ROOT / "dataset" / "processed" / "validation.csv"),
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--confidence-threshold", type=float, default=THRESHOLD)
    parser.add_argument("--margin-threshold", type=float, default=MARGIN_THRESHOLD)
    args = parser.parse_args()

    model_path = Path(args.model)
    output_path = (
        Path(args.output)
        if args.output
        else OOD_CALIBRATION_DIR / f"ood_calibration_{model_path.stem}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = ModelBundle(model_path)
    train_paths, train_labels = read_split(args.train_csv)
    val_paths, val_labels = read_split(args.validation_csv)
    print(
        f"Model: {model_path.name} | feature layer: {bundle.feature_layer} "
        f"({bundle.feature_pooling})"
    )
    print(f"Training: {len(train_paths)} | Validation: {len(val_paths)}")

    _, train_features = extract_split(bundle, train_paths, args.batch_size)
    val_probs, val_features = extract_split(bundle, val_paths, args.batch_size)

    centroids = np.stack(
        [train_features[train_labels == c].mean(axis=0) for c in range(len(CLASSES))]
    )
    feature_dim = int(train_features.shape[1])

    # Distribusi jarak fitur per kelas dari data validasi (jarak ke centroid kelas asal).
    train_distances = np.linalg.norm(
        train_features - centroids[train_labels], axis=1
    )
    val_distances_true = np.linalg.norm(
        val_features - centroids[val_labels], axis=1
    )
    distance_thresholds = []
    per_class_stats = {}
    for c, class_name in enumerate(CLASSES):
        d_train = train_distances[train_labels == c]
        d_val = val_distances_true[val_labels == c]
        threshold = float(np.percentile(d_val, args.percentile))
        distance_thresholds.append(threshold)
        per_class_stats[class_name] = {
            "train_count": int(len(d_train)),
            "validation_count": int(len(d_val)),
            "train_distance_mean": round(float(d_train.mean()), 4),
            "train_distance_std": round(float(d_train.std()), 4),
            "validation_distance_mean": round(float(d_val.mean()), 4),
            "validation_distance_std": round(float(d_val.std()), 4),
            "validation_distance_percentiles": {
                str(q): round(float(np.percentile(d_val, q)), 4)
                for q in [50, 90, 95, 97.5, 99, 100]
            },
            "distance_threshold": round(threshold, 4),
        }

    # Validasi simulasi rule hybrid (inference: jarak ke centroid kelas prediksi).
    val_pred = np.argmax(val_probs, axis=1)
    val_top = np.max(val_probs, axis=1)
    sorted_probs = np.sort(val_probs, axis=1)
    val_margin = (sorted_probs[:, -1] - sorted_probs[:, -2]) * 100.0
    val_confidence = val_top * 100.0
    val_pred_distances = np.linalg.norm(
        val_features - centroids[val_pred], axis=1
    )
    thresholds_arr = np.asarray(distance_thresholds)
    accepted = (
        (val_confidence >= args.confidence_threshold)
        & (val_margin >= args.margin_threshold)
        & (val_pred_distances <= thresholds_arr[val_pred])
    )
    raw_accuracy = float((val_pred == val_labels).mean())
    accepted_labels_accuracy = (
        float((val_pred[accepted] == val_labels[accepted]).mean())
        if accepted.any()
        else 0.0
    )
    correct_mask = val_pred == val_labels
    calibration = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_file": model_path.name,
        "model_sha256": file_sha256(model_path),
        "feature_layer": bundle.feature_layer,
        "feature_pooling": bundle.feature_pooling,
        "feature_dim": feature_dim,
        "classes": CLASSES,
        "centroids": [[float(v) for v in row] for row in centroids],
        "distance_thresholds": [float(v) for v in distance_thresholds],
        "distance_threshold_percentile": args.percentile,
        "confidence_threshold": args.confidence_threshold,
        "margin_threshold": args.margin_threshold,
        "decision_rule": (
            "confidence >= confidence_threshold AND "
            "probability_margin >= margin_threshold AND "
            "feature_distance <= distance_threshold[predicted_class]"
        ),
        "calibration_data": {
            "train_csv": str(Path(args.train_csv).resolve()),
            "validation_csv": str(Path(args.validation_csv).resolve()),
            "train_images": int(len(train_paths)),
            "validation_images": int(len(val_paths)),
            "validation_raw_accuracy": round(raw_accuracy, 6),
            "validation_confidence_percentiles": {
                str(q): round(float(np.percentile(val_confidence, q)), 4)
                for q in [0, 0.5, 1, 5, 50, 100]
            },
            "validation_margin_percentiles": {
                str(q): round(float(np.percentile(val_margin, q)), 4)
                for q in [0, 0.5, 1, 5, 50, 100]
            },
            "validation_min_confidence_correct": round(
                float(val_confidence[correct_mask].min()), 4
            ),
            "validation_min_margin_correct": round(
                float(val_margin[correct_mask].min()), 4
            ),
            "validation_accepted": int(accepted.sum()),
            "validation_rejected": int((~accepted).sum()),
            "validation_frr": round(float(1.0 - accepted.mean()), 6),
            "validation_known_classification_accuracy_on_accepted": round(
                accepted_labels_accuracy, 6
            ),
            "per_class_distance_distribution": per_class_stats,
            "notes": [
                "Centroid dihitung dari split training; threshold jarak dari persentil distribusi jarak fitur split validasi.",
                "Split test internal dan folder external_test tidak dipakai untuk kalibrasi.",
                "Distribusi confidence/margin data validasi sangat jenuh (mendekati 100%), sehingga threshold confidence mempertahankan nilai operasional yang dikonfigurasi dan margin memakai batas bawah konservatif.",
            ],
        },
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(calibration, handle, indent=2, ensure_ascii=False)
    print(f"Kalibrasi tersimpan: {output_path}")
    print(
        "Feature layer:",
        bundle.feature_layer,
        "| dim:",
        feature_dim,
        "| thresholds:",
        [round(v, 3) for v in distance_thresholds],
    )
    print(
        f"Validasi: raw acc={raw_accuracy*100:.2f}% | "
        f"FRR={calibration['calibration_data']['validation_frr']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
