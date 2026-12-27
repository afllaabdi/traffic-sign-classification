import argparse
import csv
import json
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
    OOD_DISTANCE_SCALE,
    THRESHOLD,
)
from app.ood import (  # noqa: E402
    HybridOODDetector,
    calibration_path_for,
    load_image,
)

CLASS_MAPPING = {1: 0, 2: 1, 13: 2}
EXTERNAL_FOLDER_TO_CLASS = {
    "speed_limit_30": 0,
    "speed_limit_50": 1,
    "yield": 2,
}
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


def analyze_paths(detector, paths, batch_size=128):
    results = []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start : start + batch_size]
        batch = np.stack([load_image(path) for path in chunk])
        results.extend(detector.analyze_batch(batch))
    return results


def binary_metrics(records):
    known = [r for r in records if r["actual_known"]]
    unknown = [r for r in records if not r["actual_known"]]
    known_recognized = sum(1 for r in known if r["status"] == "RECOGNIZED")
    known_rejected = sum(1 for r in known if r["status"] == "UNKNOWN")
    unknown_rejected = sum(1 for r in unknown if r["status"] == "UNKNOWN")
    unknown_accepted = sum(1 for r in unknown if r["status"] == "RECOGNIZED")

    tp = unknown_rejected
    fn = unknown_accepted
    tn = known_recognized
    fp = known_rejected
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall)
        else None
    )
    far = fn / (tp + fn) if (tp + fn) else None
    frr = fp / (fp + tn) if (fp + tn) else None
    accuracy = (tp + tn) / len(records) if records else None

    known_correct = sum(
        1
        for r in known
        if r["predicted_index"] == r["true_index"]
    )
    known_accepted_correct = sum(
        1
        for r in known
        if r["status"] == "RECOGNIZED" and r["predicted_index"] == r["true_index"]
    )
    known_classification_accuracy = (
        known_correct / len(known) if known else None
    )
    accepted_known_classification_accuracy = (
        known_accepted_correct / known_recognized if known_recognized else None
    )
    return {
        "total": len(records),
        "known_total": len(known),
        "unknown_total": len(unknown),
        "known_recognized": tn,
        "known_rejected": fp,
        "unknown_rejected": tp,
        "unknown_accepted": fn,
        "known_classification_accuracy": known_classification_accuracy,
        "accepted_known_classification_accuracy": accepted_known_classification_accuracy,
        "unknown_detection_accuracy": recall,
        "binary_accuracy": accuracy,
        "precision_unknown": precision,
        "recall_unknown": recall,
        "f1_unknown": f1,
        "false_acceptance_rate": far,
        "false_rejection_rate": frr,
        "confusion_matrix": {
            "actual_known": {"recognized": tn, "rejected": fp},
            "actual_unknown": {"recognized": fn, "rejected": tp},
        },
        "definitions": {
            "false_acceptance_rate": "actual UNKNOWN accepted as RECOGNIZED / actual UNKNOWN",
            "false_rejection_rate": "actual KNOWN rejected as UNKNOWN / actual KNOWN",
            "precision_unknown": "TP / (TP + FP), positive class = UNKNOWN",
            "recall_unknown": "TP / (TP + FN), positive class = UNKNOWN",
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluasi Hybrid OOD SIGNIFY.")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--calibration", default=None)
    parser.add_argument(
        "--test-csv", default=str(PROJECT_ROOT / "dataset" / "processed" / "test.csv")
    )
    parser.add_argument(
        "--external-dir", default=str(PROJECT_ROOT / "external_test")
    )
    parser.add_argument(
        "--output", default=str(PROJECT_ROOT / "results" / "ood_evaluation.json")
    )
    parser.add_argument(
        "--csv-output",
        default=str(PROJECT_ROOT / "results" / "ood_external_predictions.csv"),
    )
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    model_path = Path(args.model)
    calibration_path = (
        Path(args.calibration)
        if args.calibration
        else calibration_path_for(model_path, OOD_CALIBRATION_DIR)
    )
    output_path = Path(args.output)
    csv_output_path = Path(args.csv_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_output_path.parent.mkdir(parents=True, exist_ok=True)

    detector = HybridOODDetector(
        model_path=model_path,
        calibration_path=calibration_path,
        classes=CLASSES,
        confidence_threshold=THRESHOLD,
        margin_threshold=MARGIN_THRESHOLD,
        distance_scale=OOD_DISTANCE_SCALE,
    )
    bundle, calibration = detector.load()
    print(f"Model: {model_path.name} | calibration: {calibration_path.name}")

    # 1) Internal test split (known only) - held out from calibration.
    test_paths, test_labels = read_split(args.test_csv)
    test_results = analyze_paths(detector, test_paths, args.batch_size)
    internal_records = []
    for path, true_idx, analysis in zip(test_paths, test_labels, test_results):
        internal_records.append(
            {
                "path": str(path),
                "actual_known": True,
                "true_index": int(true_idx),
                "predicted_index": analysis["predicted_index"],
                "recognized": analysis["recognized"],
                "status": "RECOGNIZED" if analysis["recognized"] else "UNKNOWN",
                "predicted_class": CLASSES[analysis["predicted_index"]],
                "true_class": CLASSES[int(true_idx)],
                "confidence": analysis["confidence_score"],
                "probability_margin": analysis["probability_margin"],
                "feature_distance": analysis["feature_distance"],
                "feature_distance_threshold": analysis[
                    "feature_distance_threshold"
                ],
                "rejection_reason": analysis["rejection_reason"],
            }
        )
    internal_metrics = binary_metrics(internal_records)

    # 2) External test folder (known + unknown).
    external_dir = Path(args.external_dir)
    external_entries = []
    for folder in sorted(external_dir.iterdir()):
        if not folder.is_dir():
            continue
        folder_name = folder.name.lower()
        if folder_name == "unknown":
            actual_known = False
            true_idx = None
        elif folder_name in EXTERNAL_FOLDER_TO_CLASS:
            actual_known = True
            true_idx = EXTERNAL_FOLDER_TO_CLASS[folder_name]
        else:
            continue
        for file_path in sorted(folder.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                external_entries.append(
                    (folder_name, actual_known, true_idx, file_path)
                )
    external_paths = [entry[3] for entry in external_entries]
    external_results = analyze_paths(detector, external_paths, args.batch_size)
    external_records = []
    for (folder_name, actual_known, true_idx, path), analysis in zip(
        external_entries, external_results
    ):
        external_records.append(
            {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "folder": folder_name,
                "actual_known": actual_known,
                "true_index": true_idx,
                "predicted_index": analysis["predicted_index"],
                "recognized": analysis["recognized"],
                "status": "RECOGNIZED" if analysis["recognized"] else "UNKNOWN",
                "predicted_class": CLASSES[analysis["predicted_index"]],
                "true_class": CLASSES[true_idx] if true_idx is not None else "UNKNOWN",
                "confidence": analysis["confidence_score"],
                "probability_margin": analysis["probability_margin"],
                "feature_distance": analysis["feature_distance"],
                "feature_distance_threshold": analysis[
                    "feature_distance_threshold"
                ],
                "rejection_reason": analysis["rejection_reason"],
            }
        )
    external_metrics = binary_metrics(external_records)

    # 3) Combined evaluation: internal test known + external test.
    combined_records = [
        {**record, "source": "internal_test"} for record in internal_records
    ] + [{**record, "source": "external_test"} for record in external_records]
    combined_metrics = binary_metrics(combined_records)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_file": model_path.name,
        "calibration_file": calibration_path.name,
        "feature_layer": calibration.feature_layer,
        "feature_pooling": calibration.feature_pooling,
        "feature_dim": int(calibration.centroids.shape[1]),
        "distance_thresholds": {
            CLASSES[c]: float(calibration.distance_thresholds[c])
            for c in range(len(CLASSES))
        },
        "distance_threshold_percentile": calibration.distance_percentile,
        "confidence_threshold": THRESHOLD,
        "margin_threshold": MARGIN_THRESHOLD,
        "calibration_validation": calibration.calibration_data,
        "evaluation": {
            "internal_test_known": internal_metrics,
            "external_test": {
                "metrics": external_metrics,
                "per_image": external_records,
            },
            "combined_known_and_external_unknown": combined_metrics,
        },
        "limitations": [
            "Folder external_test hanya memiliki 6 gambar (4 known, 2 unknown), sehingga precision/recall/F1 unknown sangat sensitif terhadap sampel kecil.",
            "Satu gambar unknown adalah rambu 80 km/h (near-OOD) dan satu lagi foto kuda (far-OOD); belum mencakup variasi ban, ruangan, kendaraan, dan benda lain yang lebih luas.",
            "Threshold jarak fitur mengikuti persentil 95 distribusi validasi sehingga sekitar 5% data known validasi ikut ditolak (FRR internal).",
            "Model sangat overconfident pada sebagian input OOD (confidence dan margin mendekati 100%), sehingga feature-space distance menjadi indikator utama penolakan.",
            "Distribusi confidence/margin validasi jenuh mendekati 100%; threshold confidence mempertahankan nilai operasional 70% dan margin memakai batas bawah konservatif 10 poin persentase.",
            "Hasil OOD detection bersifat probabilistik dan tidak menjamin deteksi sempurna pada semua kondisi gambar.",
        ],
    }

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    fieldnames = [
        "path",
        "folder",
        "actual_known",
        "true_class",
        "predicted_class",
        "status",
        "confidence",
        "probability_margin",
        "feature_distance",
        "feature_distance_threshold",
        "rejection_reason",
    ]
    with open(csv_output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in external_records:
            writer.writerow({key: record.get(key) for key in fieldnames})

    print(f"Laporan evaluasi tersimpan: {output_path}")
    print(f"CSV prediksi eksternal: {csv_output_path}")
    for name, metrics in [
        ("Internal test known", internal_metrics),
        ("External test", external_metrics),
        ("Combined", combined_metrics),
    ]:
        print(f"--- {name} ---")
        print(
            f"  known={metrics['known_total']} unknown={metrics['unknown_total']} "
            f"FRR={metrics['false_rejection_rate']} FAR={metrics['false_acceptance_rate']}"
        )
        print(
            f"  known_acc={metrics['known_classification_accuracy']} "
            f"unknown_recall={metrics['recall_unknown']} "
            f"precision={metrics['precision_unknown']} "
            f"f1={metrics['f1_unknown']}"
        )
        print(f"  confusion={metrics['confusion_matrix']}")


if __name__ == "__main__":
    main()
