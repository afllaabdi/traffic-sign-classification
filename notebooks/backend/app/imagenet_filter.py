from __future__ import annotations

import threading
from typing import Any

import numpy as np
from PIL import Image

from app.config import IMAGENET_FILTER_THRESHOLD

IMAGENET_INPUT_SIZE = (224, 224)

BLACKLIST_IDS = frozenset(
    set(range(7, 25))
    | set(range(80, 101))
    | set(range(127, 147))
    | set(range(151, 269))
    | set(range(281, 286))
    | {
        339,
        400,
        407,
        410,
        411,
        412,
        414,
        415,
        418,
        423,
        424,
        425,
        427,
        431,
        433,
        434,
        435,
        436,
        437,
        440,
        441,
        443,
        444,
        445,
        448,
        449,
        452,
        453,
        454,
        455,
        459,
        460,
        462,
        463,
        466,
        467,
        468,
        469,
        470,
        473,
        475,
        478,
        479,
        481,
        482,
        483,
        485,
        487,
        489,
        492,
        493,
        495,
        497,
        498,
        499,
        500,
        502,
        504,
        505,
        508,
        511,
        512,
        514,
        515,
        516,
        517,
        519,
        520,
        521,
        525,
        526,
        527,
        528,
        529,
        532,
        533,
        534,
        535,
        536,
        538,
        539,
        540,
        544,
        545,
        547,
        548,
        549,
        550,
        555,
        559,
        561,
        562,
        563,
        564,
        565,
        567,
        568,
        569,
        572,
        573,
        575,
        578,
        580,
        581,
        582,
        585,
        586,
        588,
        589,
        590,
        592,
        595,
        601,
        606,
        608,
        609,
        610,
        614,
        617,
        618,
        619,
        620,
        621,
        624,
        627,
        630,
        632,
        634,
        636,
        637,
        638,
        639,
        643,
        647,
        648,
        651,
        653,
        654,
        655,
        656,
        658,
        659,
        660,
        662,
        663,
        664,
        665,
        668,
        670,
        671,
        673,
        674,
        675,
        681,
        682,
        685,
        686,
        689,
        697,
        698,
        700,
        703,
        705,
        706,
        707,
        709,
        710,
        711,
        713,
        716,
        717,
        718,
        720,
        721,
        725,
        727,
        728,
        729,
        730,
        731,
        734,
        735,
        736,
        737,
        738,
        742,
        743,
        748,
        749,
        750,
        751,
        754,
        757,
        760,
        761,
        762,
        765,
        766,
        767,
        769,
        770,
        773,
        774,
        775,
        779,
        785,
        786,
        788,
        790,
        791,
        793,
        797,
        799,
        802,
        803,
        804,
        806,
        809,
        811,
        813,
        817,
        820,
        821,
        825,
        827,
        828,
        829,
        831,
        832,
        834,
        836,
        837,
        839,
        841,
        844,
        846,
        849,
        850,
        851,
        856,
        857,
        858,
        859,
        860,
        861,
        863,
        864,
        865,
        866,
        867,
        868,
        869,
        870,
        873,
        874,
        879,
        880,
        882,
        883,
        886,
        887,
        888,
        891,
        893,
        894,
        896,
        897,
        898,
        899,
        900,
        901,
        903,
        907,
        909,
        910,
        912,
        915,
        917,
        918,
        921,
        923,
        999,
    }
)
BLACKLIST_INDEX = np.array(sorted(BLACKLIST_IDS), dtype=np.int32)


class ImageNetFilter:
    def __init__(self, threshold: float = IMAGENET_FILTER_THRESHOLD):
        self.threshold = float(threshold)
        self._model = None
        self._preprocess_input = None
        self._decode_predictions = None
        self._load_error: str | None = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            raise RuntimeError(self._load_error)
        with self._lock:
            if self._model is not None:
                return self._model
            if self._load_error is not None:
                raise RuntimeError(self._load_error)
            try:
                from tensorflow.keras.applications.mobilenet_v2 import (
                    MobileNetV2,
                    decode_predictions,
                    preprocess_input,
                )

                model = MobileNetV2(weights="imagenet", include_top=True)
                self._model = model
                self._preprocess_input = preprocess_input
                self._decode_predictions = decode_predictions
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise RuntimeError(self._load_error) from exc
        return self._model

    def _unavailable(self, reason: str) -> dict[str, Any]:
        return {
            "status": "UNAVAILABLE",
            "label": None,
            "confidence": None,
            "reason": reason,
            "blacklist_probability": None,
            "threshold": self.threshold,
        }

    def analyze(self, image: Image.Image) -> dict[str, Any]:
        try:
            model = self._load()
            rgb = image.convert("RGB").resize(
                IMAGENET_INPUT_SIZE, Image.Resampling.BILINEAR
            )
            arr = np.asarray(rgb, dtype=np.float32)
            arr = self._preprocess_input(arr)
            batch = np.expand_dims(arr, axis=0)
            probs = np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float32)
            if probs.shape != (1000,):
                raise RuntimeError(
                    f"Unexpected ImageNet output shape: {probs.shape}"
                )
            top_idx = int(np.argmax(probs))
            top_conf = float(probs[top_idx])
            blacklist_probability = float(probs[BLACKLIST_INDEX].sum())
            decoded = self._decode_predictions(probs[None, :], top=1)[0]
            top_label = decoded[0][1] if decoded else f"class_{top_idx}"
            rejected = (
                top_idx in BLACKLIST_IDS
                and blacklist_probability >= self.threshold
            )
            if rejected:
                status = "REJECTED"
                reason = (
                    f"High-confidence foreign object detected: {top_label} "
                    f"({top_conf * 100:.2f}% top-1, "
                    f"{blacklist_probability * 100:.2f}% blocked-class mass)."
                )
            else:
                status = "PASSED"
                reason = (
                    f"ImageNet top prediction '{top_label}' is not a "
                    "high-confidence blocked foreign object."
                )
            return {
                "status": status,
                "label": top_label,
                "confidence": round(top_conf * 100, 2),
                "reason": reason,
                "blacklist_probability": round(blacklist_probability * 100, 2),
                "threshold": self.threshold,
            }
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if len(message) > 240:
                message = message[:237] + "..."
            return self._unavailable(
                "ImageNet pre-filter unavailable; continuing with Custom CNN "
                f"and Hybrid OOD. Detail: {message}"
            )


_filter: ImageNetFilter | None = None
_filter_lock = threading.Lock()


def get_imagenet_filter() -> ImageNetFilter:
    global _filter
    if _filter is None:
        with _filter_lock:
            if _filter is None:
                _filter = ImageNetFilter(IMAGENET_FILTER_THRESHOLD)
    return _filter
