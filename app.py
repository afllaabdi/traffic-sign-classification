from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

try:
    import tensorflow as tf
except ImportError:  # pragma: no cover
    tf = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants & Domain Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "custom_cnn_augmented.keras"
RESULTS_CSV = BASE_DIR / "results" / "model_evaluation.csv"

IMG_SIZE = (96, 96)
UNKNOWN_THRESHOLD = 0.70  # 70%

# Pertahankan urutan CLASS_NAMES sesuai proses training
CLASS_NAMES: tuple[str, ...] = (
    "Speed Limit 30 km/h",
    "Speed Limit 50 km/h",
    "Yield",
)

PAGES: tuple[str, ...] = (
    "Recognition",
    "Model Performance",
    "About",
)

# Metrik resmi hasil eksperimen (fallback jika results/model_evaluation.csv tidak ada)
EXPERIMENT_ROWS: list[dict[str, Any]] = [
    {
        "Experiment": "Custom CNN Augmented",
        "Accuracy": 100.00,
        "Precision": 100.00,
        "Recall": 100.00,
        "F1-Score": 100.00,
    },
    {
        "Experiment": "Custom CNN Original",
        "Accuracy": 99.60,
        "Precision": 99.60,
        "Recall": 99.60,
        "F1-Score": 99.60,
    },
    {
        "Experiment": "MobileNetV2 Original",
        "Accuracy": 97.59,
        "Precision": 97.62,
        "Recall": 97.62,
        "F1-Score": 97.62,
    },
    {
        "Experiment": "MobileNetV2 Augmented",
        "Accuracy": 97.39,
        "Precision": 97.48,
        "Recall": 97.41,
        "F1-Score": 97.41,
    },
]

# Color Tokens (Minimalist Industrial Software Interface)
COLOR_BG = "#FFFFFF"
COLOR_SURFACE = "#F7F7F7"
COLOR_TEXT = "#171717"
COLOR_MUTED = "#737373"
COLOR_BORDER = "#E5E5E5"
COLOR_ACCENT = "#DC2626"
COLOR_SUCCESS = "#15803D"
COLOR_WARNING = "#D97706"


@dataclass
class PredictionResult:
    predicted_class: str
    raw_top_class: str
    confidence: float
    is_recognized: bool
    probabilities: dict[str, float]
    image_size: tuple[int, int]
    image_mode: str


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
def inject_industrial_styles() -> None:
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                color: {COLOR_TEXT};
                background-color: {COLOR_BG};
            }}

            .block-container {{
                max-width: 1180px;
                padding-top: 1.5rem;
                padding-bottom: 3rem;
            }}

            .tsr-header {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 1rem;
                padding-bottom: 1rem;
                margin-bottom: 1.75rem;
                border-bottom: 1px solid {COLOR_BORDER};
                flex-wrap: wrap;
            }}
            .tsr-brand {{
                display: flex;
                align-items: center;
                gap: 0.75rem;
            }}
            .tsr-title {{
                font-size: 0.95rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: {COLOR_TEXT};
                margin: 0;
            }}
            .tsr-subtitle {{
                font-size: 0.75rem;
                color: {COLOR_MUTED};
                margin: 0;
            }}

            .tsr-panel {{
                background: {COLOR_BG};
                border: 1px solid {COLOR_BORDER};
                border-radius: 6px;
                padding: 1.25rem;
                margin-bottom: 1rem;
            }}
            .tsr-panel-muted {{
                background: {COLOR_SURFACE};
                border: 1px solid {COLOR_BORDER};
                border-radius: 6px;
                padding: 1rem 1.15rem;
                margin-bottom: 1rem;
            }}
            .tsr-label {{
                font-size: 0.72rem;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: {COLOR_MUTED};
                margin-bottom: 0.35rem;
            }}
            .tsr-kpi-value {{
                font-size: 1.65rem;
                font-weight: 600;
                font-variant-numeric: tabular-nums;
                font-feature-settings: "tnum" 1;
                color: {COLOR_TEXT};
                line-height: 1.15;
            }}
            .tsr-mono {{
                font-family: 'JetBrains Mono', monospace;
                font-variant-numeric: tabular-nums;
            }}

            .tsr-status {{
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.25rem 0.6rem;
                border-radius: 4px;
                font-size: 0.78rem;
                font-weight: 600;
                border: 1px solid;
            }}
            .tsr-status-ok {{
                color: {COLOR_SUCCESS};
                background: #F0FDF4;
                border-color: #BBF7D0;
            }}
            .tsr-status-warn {{
                color: {COLOR_WARNING};
                background: #FFFBEB;
                border-color: #FDE68A;
            }}
            .tsr-status-err {{
                color: {COLOR_ACCENT};
                background: #FEF2F2;
                border-color: #FECACA;
            }}

            .prob-row {{
                margin-bottom: 0.75rem;
            }}
            .prob-meta {{
                display: flex;
                justify-content: space-between;
                font-size: 0.84rem;
                margin-bottom: 0.25rem;
            }}
            .prob-track {{
                height: 6px;
                width: 100%;
                background: {COLOR_SURFACE};
                border: 1px solid {COLOR_BORDER};
                border-radius: 4px;
                overflow: hidden;
            }}
            .prob-fill {{
                height: 100%;
                background: {COLOR_TEXT};
            }}
            .prob-fill-accent {{
                height: 100%;
                background: {COLOR_ACCENT};
            }}

            .editorial-section {{
                padding: 1.15rem 0;
                border-bottom: 1px solid {COLOR_BORDER};
            }}
            .editorial-section h3 {{
                font-size: 0.95rem;
                font-weight: 600;
                margin: 0 0 0.45rem 0;
                color: {COLOR_TEXT};
            }}
            .editorial-section p, .editorial-section li {{
                font-size: 0.9rem;
                line-height: 1.65;
                color: #333333;
            }}

            div.stButton > button[kind="primary"] {{
                background-color: {COLOR_ACCENT};
                color: #FFFFFF;
                border: 1px solid {COLOR_ACCENT};
                border-radius: 4px;
                font-weight: 600;
                box-shadow: none;
            }}
            div.stButton > button[kind="primary"]:hover {{
                background-color: #B91C1C;
                border-color: #B91C1C;
            }}
            div.stButton > button {{
                border-radius: 4px;
                box-shadow: none;
            }}

            [data-testid="stDataFrame"] {{
                border: 1px solid {COLOR_BORDER};
                border-radius: 6px;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sign_logo_svg() -> str:
    return (
        '<svg width="28" height="28" viewBox="0 0 28 28" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<circle cx="14" cy="14" r="12" stroke="{COLOR_ACCENT}" stroke-width="3"/>'
        f'<rect x="7.5" y="12.2" width="13" height="3.6" fill="{COLOR_TEXT}"/>'
        "</svg>"
    )


# ---------------------------------------------------------------------------
# Core ML Functions
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model(model_path: Path = MODEL_PATH) -> tuple[Any | None, str | None]:
    """Memuat model Keras sekali saja menggunakan cache resource."""
    if tf is None:
        return None, "Runtime TensorFlow tidak tersedia di lingkungan ini."
    if not model_path.exists():
        return None, f"Berkas model tidak ditemukan pada jalur: {model_path.name}"
    try:
        model = tf.keras.models.load_model(model_path, compile=False)
        return model, None
    except Exception:
        return None, "Gagal memuat model. Periksa integritas berkas model."


def preprocess_image(image: Image.Image) -> tuple[np.ndarray | None, str | None]:
    """Validasi dan konversi gambar ke RGB 96x96 ternormalisasi [0, 1] + batch dim."""
    try:
        normalized = ImageOps.exif_transpose(image).convert("RGB")
        resized = normalized.resize(IMG_SIZE, Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        if arr.shape != (IMG_SIZE[0], IMG_SIZE[1], 3):
            return None, "Dimensi gambar hasil preprocessing tidak sesuai."
        if not np.isfinite(arr).all():
            return None, "Nilai piksel gambar tidak valid."
        batch = np.expand_dims(arr, axis=0)
        return batch, None
    except Exception:
        return None, "Terjadi kesalahan saat memproses gambar."


def predict_image(
    model: Any,
    image: Image.Image,
    threshold: float = UNKNOWN_THRESHOLD,
) -> tuple[PredictionResult | None, str | None]:
    """Menjalankan inferensi dan menerapkan threshold Unknown Class Detection."""
    batch, prep_error = preprocess_image(image)
    if prep_error or batch is None:
        return None, prep_error or "Preprocessing gagal."

    try:
        preds = model.predict(batch, verbose=0)
        probs = np.asarray(preds[0], dtype=np.float64)

        if probs.ndim != 1 or probs.shape[0] != len(CLASS_NAMES):
            return None, "Keluaran probabilitas model tidak sesuai dengan jumlah kelas."

        prob_sum = float(np.sum(probs))
        if prob_sum <= 0 or not np.isfinite(prob_sum):
            return None, "Distribusi probabilitas prediksi tidak valid."
        if not np.isclose(prob_sum, 1.0, atol=1e-2):
            exp_p = np.exp(probs - np.max(probs))
            probs = exp_p / np.sum(exp_p)

        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        raw_top_class = CLASS_NAMES[top_idx]
        is_recognized = confidence >= threshold
        predicted_class = raw_top_class if is_recognized else "Unknown / Not Recognized"

        prob_map = {name: float(probs[i]) for i, name in enumerate(CLASS_NAMES)}
        result = PredictionResult(
            predicted_class=predicted_class,
            raw_top_class=raw_top_class,
            confidence=confidence,
            is_recognized=is_recognized,
            probabilities=prob_map,
            image_size=image.size,
            image_mode=image.mode,
        )
        return result, None
    except Exception:
        return None, "Proses klasifikasi gagal dijalankan."


def load_evaluation_dataframe(csv_path: Path = RESULTS_CSV) -> pd.DataFrame:
    """Membaca metrik evaluasi dari results/model_evaluation.csv dengan fallback aman."""
    required = {"Experiment", "Accuracy", "Precision", "Recall", "F1-Score"}
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            rename_map = {
                "experiment": "Experiment",
                "model": "Experiment",
                "accuracy": "Accuracy",
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1-Score",
                "f1": "F1-Score",
            }
            df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
            if required.issubset(df.columns):
                out = df[["Experiment", "Accuracy", "Precision", "Recall", "F1-Score"]].copy()
                for col in ["Accuracy", "Precision", "Recall", "F1-Score"]:
                    out[col] = pd.to_numeric(
                        out[col].astype(str).str.replace("%", "", regex=False).str.strip(),
                        errors="coerce",
                    )
                    if out[col].dropna().max() <= 1.0:
                        out[col] = out[col] * 100.0
                if not out[["Accuracy", "Precision", "Recall", "F1-Score"]].isna().any().any():
                    return out.sort_values("Accuracy", ascending=False).reset_index(drop=True)
        except Exception:
            pass
    return pd.DataFrame(EXPERIMENT_ROWS)


# ---------------------------------------------------------------------------
# Navigation & Sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> str:
    if "active_page" not in st.session_state:
        st.session_state.active_page = PAGES[0]

    with st.sidebar:
        st.markdown('<div class="tsr-label">System Spec</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="tsr-panel-muted">
                <div style="font-size:0.84rem;font-weight:600;">Custom CNN Augmented</div>
                <div style="font-size:0.78rem;color:{COLOR_MUTED};margin-top:0.2rem;">
                    Input: <span class="tsr-mono">96x96 RGB</span><br/>
                    Threshold: <span class="tsr-mono">{int(UNKNOWN_THRESHOLD * 100)}%</span><br/>
                    Test Acc: <span class="tsr-mono">100.00%</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="tsr-label">Navigation</div>', unsafe_allow_html=True)
        selected = st.radio(
            "Halaman",
            options=list(PAGES),
            index=PAGES.index(st.session_state.active_page),
            label_visibility="collapsed",
        )
        st.session_state.active_page = selected
    return selected


def render_top_header(active_page: str) -> None:
    st.markdown(
        f"""
        <div class="tsr-header">
            <div class="tsr-brand">
                {render_sign_logo_svg()}
                <div>
                    <p class="tsr-title">Traffic Sign Recognition</p>
                    <p class="tsr-subtitle">GTSRB Industrial Vision Console</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns([1, 1, 1, 3])
    for idx, page in enumerate(PAGES):
        with cols[idx]:
            btn_type = "primary" if page == active_page else "secondary"
            if st.button(page, key=f"nav_{page}", type=btn_type, use_container_width=True):
                st.session_state.active_page = page
                st.rerun()


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def render_recognition_page() -> None:
    model, model_error = load_model(MODEL_PATH)
    left_col, right_col = st.columns([1.05, 1.25], gap="large")

    with left_col:
        st.markdown('<div class="tsr-label">Image Input</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Unggah gambar rambu lalu lintas (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
        )

        pil_image: Image.Image | None = None
        if uploaded_file is not None:
            try:
                raw_img = Image.open(uploaded_file)
                raw_img.verify()
                uploaded_file.seek(0)
                pil_image = Image.open(uploaded_file)
                pil_image.load()
            except (UnidentifiedImageError, OSError, ValueError):
                st.error("File gambar rusak atau formatnya tidak dapat dibaca.")
                pil_image = None

        if pil_image is not None:
            st.image(pil_image, caption="Preview", use_container_width=True)
            w, h = pil_image.size
            st.markdown(
                f'<div style="font-size:0.78rem;color:{COLOR_MUTED};margin:0.4rem 0 0.9rem 0;" '
                f'class="tsr-mono">Dimensions: {w} x {h} px · Mode: {pil_image.mode}</div>',
                unsafe_allow_html=True,
            )

        analyze_clicked = st.button(
            "Analyze Image",
            type="primary",
            disabled=(pil_image is None or model is None),
            use_container_width=True,
        )

        if model_error:
            st.warning(model_error)

        if analyze_clicked and pil_image is not None and model is not None:
            with st.spinner("Menjalankan inferensi..."):
                result, pred_error = predict_image(model, pil_image, UNKNOWN_THRESHOLD)
            if pred_error or result is None:
                st.error(pred_error or "Klasifikasi gagal.")
                st.session_state.last_prediction = None
            else:
                st.session_state.last_prediction = result

    with right_col:
        st.markdown('<div class="tsr-label">Classification Result</div>', unsafe_allow_html=True)
        result: PredictionResult | None = st.session_state.get("last_prediction")

        if result is None:
            st.markdown(
                f"""
                <div class="tsr-panel-muted">
                    <div style="font-size:0.9rem;font-weight:500;">Menunggu input gambar</div>
                    <div style="font-size:0.82rem;color:{COLOR_MUTED};margin-top:0.25rem;">
                        Unggah gambar rambu lalu lintas lalu tekan Analyze Image.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        conf_pct = result.confidence * 100.0
        thresh_pct = UNKNOWN_THRESHOLD * 100.0

        if result.is_recognized:
            badge_html = '<span class="tsr-status tsr-status-ok">Recognized</span>'
        else:
            badge_class = "tsr-status-warn" if result.confidence >= 0.45 else "tsr-status-err"
            badge_html = f'<span class="tsr-status {badge_class}">Unknown / Not Recognized</span>'

        st.markdown(
            f"""
            <div class="tsr-panel">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;flex-wrap:wrap;">
                    <div>
                        <div class="tsr-label">Predicted Class</div>
                        <div style="font-size:1.35rem;font-weight:600;">{result.predicted_class}</div>
                    </div>
                    {badge_html}
                </div>
                <div style="margin-top:1.1rem;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;">
                    <div>
                        <div class="tsr-label">Confidence Score</div>
                        <div class="tsr-kpi-value">{conf_pct:.2f}%</div>
                    </div>
                    <div>
                        <div class="tsr-label">Threshold</div>
                        <div class="tsr-kpi-value">{thresh_pct:.0f}%</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(min(max(result.confidence, 0.0), 1.0))

        st.markdown('<div class="tsr-label" style="margin-top:1rem;">Class Probability</div>', unsafe_allow_html=True)
        for cls_name, prob in sorted(result.probabilities.items(), key=lambda x: x[1], reverse=True):
            pct = prob * 100.0
            fill_cls = "prob-fill-accent" if (result.is_recognized and cls_name == result.predicted_class) else "prob-fill"
            st.markdown(
                f"""
                <div class="prob-row">
                    <div class="prob-meta">
                        <span>{cls_name}</span>
                        <span class="tsr-mono">{pct:.2f}%</span>
                    </div>
                    <div class="prob-track">
                        <div class="{fill_cls}" style="width:{pct:.2f}%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        detail_text = (
            f"Prediksi teratas jatuh pada {result.raw_top_class} dengan skor {conf_pct:.2f}%, "
            f"memenuhi batas minimum {thresh_pct:.0f}%."
            if result.is_recognized
            else f"Skor tertinggi ({result.raw_top_class}: {conf_pct:.2f}%) berada di bawah threshold "
            f"{thresh_pct:.0f}%, sehingga ditandai sebagai Unknown."
        )
        st.markdown(
            f"""
            <div class="tsr-panel-muted">
                <div class="tsr-label">Classification Details</div>
                <div style="font-size:0.86rem;line-height:1.55;">{detail_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _plot_metrics_chart(df: pd.DataFrame) -> plt.Figure:
    plt.rcParams["font.family"] = "sans-serif"
    fig, ax = plt.subplots(figsize=(9.2, 3.6), dpi=150)
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_BG)

    experiments = df["Experiment"].tolist()
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(experiments))
    width = 0.18

    palette = [COLOR_ACCENT, "#171717", "#525252", "#A3A3A3"]
    for i, metric in enumerate(metrics):
        vals = df[metric].to_numpy(dtype=float)
        offset = (i - 1.5) * width
        ax.bar(x + offset, vals, width=width, label=metric, color=palette[i], edgecolor="none")

    ax.set_ylim(94, 101.2)
    ax.set_xticks(x)
    ax.set_xticklabels(experiments, fontsize=8.5, color=COLOR_TEXT)
    ax.set_ylabel("Score (%)", fontsize=8.5, color=COLOR_MUTED)
    ax.tick_params(axis="y", labelsize=8, colors=COLOR_MUTED)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, color=COLOR_BORDER, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLOR_BORDER)
    ax.spines["bottom"].set_color(COLOR_BORDER)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper right")
    fig.tight_layout()
    return fig


def _load_or_fallback_cm(name: str, fallback: np.ndarray) -> tuple[np.ndarray, bool]:
    cm_dir = BASE_DIR / "results" / "confusion_matrices"
    npy_path = cm_dir / f"{name}.npy"
    if npy_path.exists():
        try:
            arr = np.load(npy_path)
            if arr.shape == (3, 3):
                return arr.astype(int), True
        except Exception:
            pass
    return fallback, False


def _plot_confusion_matrices() -> tuple[plt.Figure, bool]:
    specs = [
        ("custom_cnn_augmented", "Custom CNN Augmented (Best)", np.array([[167, 0, 0], [0, 167, 0], [0, 0, 165]], dtype=int)),
        ("custom_cnn_original", "Custom CNN Original", np.array([[166, 1, 0], [1, 166, 0], [0, 0, 165]], dtype=int)),
        ("mobilenetv2_original", "MobileNetV2 Original", np.array([[163, 3, 1], [4, 162, 1], [3, 3, 159]], dtype=int)),
        ("mobilenetv2_augmented", "MobileNetV2 Augmented", np.array([[162, 4, 1], [5, 161, 1], [2, 4, 159]], dtype=int)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.6), dpi=150)
    fig.patch.set_facecolor(COLOR_BG)
    labels = ["30 km/h", "50 km/h", "Yield"]
    all_from_disk = True

    for ax, (key, title, fallback_cm) in zip(axes.flat, specs):
        cm, from_disk = _load_or_fallback_cm(key, fallback_cm)
        all_from_disk = all_from_disk and from_disk
        is_best = "Best" in title
        cmap = "Reds" if is_best else "Greys"
        ax.imshow(cm, cmap=cmap, aspect="auto")
        ax.set_title(title, fontsize=8.5, fontweight="bold", color=COLOR_ACCENT if is_best else COLOR_TEXT, pad=8)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7.5, color=COLOR_TEXT)
        ax.set_yticklabels(labels, fontsize=7.5, color=COLOR_TEXT)

        thresh = cm.max() * 0.55 if cm.max() > 0 else 0
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = cm[r, c]
                txt_color = "#FFFFFF" if val > thresh else COLOR_TEXT
                ax.text(c, r, str(val), ha="center", va="center", color=txt_color, fontsize=8)

    fig.tight_layout(pad=1.6)
    return fig, all_from_disk


def render_performance_page() -> None:
    df = load_evaluation_dataframe(RESULTS_CSV)
    best_row = df.iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        (k1, "Best Model", str(best_row["Experiment"])),
        (k2, "Best Accuracy", f"{float(best_row['Accuracy']):.2f}%"),
        (k3, "Total Experiments", str(len(df))),
        (k4, "Target Classes", str(len(CLASS_NAMES))),
    ]
    for col, label, val in kpis:
        with col:
            st.markdown(
                f'<div class="tsr-panel"><div class="tsr-label">{label}</div>'
                f'<div style="font-size:1.05rem;font-weight:600;" class="tsr-mono">{val}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="tsr-label">Experiment Comparison</div>', unsafe_allow_html=True)
    display_df = df[["Experiment", "Accuracy", "Precision", "Recall", "F1-Score"]].copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-Score"]:
        display_df[col] = display_df[col].map(lambda v: f"{float(v):.2f}%")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="tsr-label" style="margin-top:1.25rem;">Metrics Comparison</div>', unsafe_allow_html=True)
    fig_bar = _plot_metrics_chart(df)
    st.pyplot(fig_bar, use_container_width=True)
    plt.close(fig_bar)

    st.markdown('<div class="tsr-label" style="margin-top:1.25rem;">Confusion Matrices</div>', unsafe_allow_html=True)
    fig_cm, all_from_disk = _plot_confusion_matrices()
    if not all_from_disk:
        st.caption(
            "Menampilkan fallback confusion matrix (3x3). Simpan file .npy di results/confusion_matrices/ "
            "untuk memuat artefak evaluasi asli secara otomatis."
        )
    st.pyplot(fig_cm, use_container_width=True)
    plt.close(fig_cm)


def render_about_page() -> None:
    sections = [
        (
            "1. Project Overview",
            "Aplikasi klasifikasi rambu lalu lintas berbasis GTSRB untuk proyek UAP/UAS Machine Learning, "
            "dirancang dengan antarmuka industrial yang mengutamakan keterbacaan dan presisi.",
        ),
        (
            "2. Dataset Information",
            "Menggunakan subset kelas terpilih dari German Traffic Sign Recognition Benchmark (GTSRB) "
            "dengan standarisasi input RGB berukuran 96 x 96 piksel dan normalisasi rentang [0, 1].",
        ),
        (
            "3. Classification Classes",
            "Speed Limit 30 km/h, Speed Limit 50 km/h, dan Yield (urutan indeks dipertahankan identik "
            "dengan tahap pelatihan).",
        ),
        (
            "4. Deep Learning Architectures",
            "Membandingkan Custom CNN dan MobileNetV2 pada skenario pelatihan Original maupun Augmented. "
            "Custom CNN Augmented menjadi model terbaik dengan akurasi uji 100.00%.",
        ),
        (
            "5. Experimental Design",
            "Empat eksperimen dievaluasi menggunakan pembagian data yang konsisten dan augmentasi citra "
            "untuk menguji ketahanan terhadap variasi pencahayaan serta sudut pandang.",
        ),
        (
            "6. Evaluation Metrics",
            "Kinerja diukur melalui Accuracy, Precision, Recall, dan F1-Score, dibaca otomatis dari "
            "results/model_evaluation.csv jika tersedia.",
        ),
        (
            "7. Unknown Class Detection",
            "Probabilitas maksimum softmax dibandingkan terhadap threshold 70%. Jika berada di bawah "
            "batas tersebut, sistem menandai hasil sebagai Unknown / Not Recognized.",
        ),
    ]
    for title, body in sections:
        st.markdown(
            f'<div class="editorial-section"><h3>{title}</h3><p>{body}</p></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Traffic Sign Recognition",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_industrial_styles()

    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None

    active_page = render_sidebar()
    render_top_header(active_page)

    if active_page == "Recognition":
        render_recognition_page()
    elif active_page == "Model Performance":
        render_performance_page()
    else:
        render_about_page()


if __name__ == "__main__":
    main()
