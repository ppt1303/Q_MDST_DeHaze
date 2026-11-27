# -*- coding: utf-8 -*-
"""
Q-MDST Streamlit dashboard
Classical H2C vs 4-Qubit QH2C vs 6-Qubit QH2C

Place this file at the repository root:
MDST-Dehaze/app.py

Run with the 6Q environment:
    .\\.venv6q\\Scripts\\python.exe -m streamlit run .\\app.py
"""

from __future__ import annotations

import hashlib
import io
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

# ---------------------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPERIMENT = ROOT / "results" / "checkpoints" / "QMDST_Research_v1"

CLASSICAL_CKPT = EXPERIMENT / "H2C_Classical" / "Sen_Best_PSNR.pth"
DECODER_CKPT = EXPERIMENT / "Tde.pth"

QUANTUM_CHECKPOINTS = {
    "Best PSNR": {
        "4 Qubit": EXPERIMENT / "QH2C_Hybrid_Full_v1" / "QSen_Best_PSNR.pth",
        "6 Qubit": EXPERIMENT / "QH2C_Hybrid_6Q_Full_v1" / "QSen_Best_PSNR.pth",
    },
    "Best SSIM": {
        "4 Qubit": EXPERIMENT / "QH2C_Hybrid_Full_v1" / "QSen_Best_SSIM.pth",
        "6 Qubit": EXPERIMENT / "QH2C_Hybrid_6Q_Full_v1" / "QSen_Best_SSIM.pth",
    },
}

# Unified validation results already measured by the user's evaluation scripts.
# These are benchmark values on 175 validation patches / 5 scenes, not
# metrics computed from the currently uploaded photograph.
VALIDATION_BENCHMARKS = {
    "Best PSNR": {
        "Classical": {"PSNR": 14.472507, "SSIM": 0.5162171814508103},
        "4 Qubit": {"PSNR": 14.376606, "SSIM": 0.4922007330353265},
        "6 Qubit": {"PSNR": 14.352109, "SSIM": 0.502695943210822},
    },
    "Best SSIM": {
        "Classical": {"PSNR": 14.472507, "SSIM": 0.5162171814508103},
        "4 Qubit": {"PSNR": 13.591325, "SSIM": 0.5088081513987551},
        "6 Qubit": {"PSNR": 14.177472, "SSIM": 0.5146489546505073},
    },
}

PATCH_SIZE = 256
OVERLAP = 128
FULL_FRAME_LIMIT = 1024 * 1024
AUTO_MODE = "Tự động (ưu tiên toàn ảnh)"
FULL_MODE = "Toàn ảnh (không chia patch)"
TILE_MODE = "Patch mềm (Hann, overlap 128 px)"
ALLOWED_IMAGE_TYPES = ["png", "jpg", "jpeg", "webp"]


# ---------------------------------------------------------------------
# STREAMLIT PAGE + STYLE
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Q-MDST | Dehazing Comparison",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at 5% 0%, rgba(68, 145, 255, .10), transparent 27%),
            linear-gradient(180deg, #f7faff 0%, #f4f7fc 100%);
    }
    .block-container {padding-top: 1.35rem; padding-bottom: 2rem; max-width: 1600px;}
    .hero {
        padding: 1.25rem 1.5rem;
        border-radius: 20px;
        background: linear-gradient(110deg, #102b55 0%, #1767b7 62%, #3a9be8 100%);
        color: white;
        box-shadow: 0 10px 28px rgba(20, 71, 130, .16);
        margin-bottom: 1rem;
    }
    .hero h1 {font-size: 2rem; margin: 0 0 .35rem 0; color: white;}
    .hero p {font-size: 1rem; margin: 0; color: #e7f2ff;}
    .section-card {
        background: rgba(255,255,255,.88);
        border: 1px solid #dce8f8;
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 0 4px 16px rgba(25, 69, 120, .06);
    }
    .model-title {
        font-size: 1.15rem;
        font-weight: 750;
        color: #12345c;
        margin: .1rem 0 .55rem 0;
    }
    .muted {color: #64748b; font-size: .88rem;}
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2eaf5;
        border-radius: 13px;
        padding: .75rem .9rem;
        box-shadow: 0 3px 12px rgba(25, 69, 120, .045);
    }
    div[data-testid="stMetricLabel"] p {font-weight: 650;}
    .stButton > button[kind="primary"] {
        border-radius: 12px;
        font-weight: 750;
        min-height: 3rem;
        background: linear-gradient(90deg, #1769bd, #2689df);
        border: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🌫️ Q-MDST | Hệ thống so sánh khử sương mù</h1>
      <p>Classical H2C · Quantum 4 Qubit · Quantum 6 Qubit | Một ảnh đầu vào, ba kết quả đầu ra, một bảng so sánh.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# CHECKPOINT / MODEL LOADING
# ---------------------------------------------------------------------

def _load_state_dict(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint không phải state_dict: {path}")
    return state


@st.cache_resource(show_spinner="Đang nạp Classical, 4-Qubit, 6-Qubit và decoder...")
def load_models(checkpoint_selection: str):
    """Load all trained encoders and the shared frozen teacher decoder once."""
    from models import DSNet
    from models.QDSNet import QDSNetEncoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    required = [
        CLASSICAL_CKPT,
        DECODER_CKPT,
        QUANTUM_CHECKPOINTS[checkpoint_selection]["4 Qubit"],
        QUANTUM_CHECKPOINTS[checkpoint_selection]["6 Qubit"],
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Thiếu checkpoint cần thiết:\n" + "\n".join(missing)
        )

    classical_state = _load_state_dict(CLASSICAL_CKPT)
    state_4q = _load_state_dict(QUANTUM_CHECKPOINTS[checkpoint_selection]["4 Qubit"])
    state_6q = _load_state_dict(QUANTUM_CHECKPOINTS[checkpoint_selection]["6 Qubit"])
    decoder_state = _load_state_dict(DECODER_CKPT)

    q_key = "quantum_modulation.quantum.weights"
    if q_key not in state_4q or state_4q[q_key].numel() != 24:
        raise RuntimeError("Checkpoint 4-Qubit không có đúng 24 tham số quantum.")
    if q_key not in state_6q or state_6q[q_key].numel() != 36:
        raise RuntimeError("Checkpoint 6-Qubit không có đúng 36 tham số quantum.")

    if len(classical_state) != 124:
        raise RuntimeError(
            f"Classical checkpoint cần 124 tensors, hiện có {len(classical_state)}."
        )

    classical = DSNet.Encoder().to(device)
    classical.load_state_dict(classical_state, strict=True)
    classical.eval()

    hybrid_4q = QDSNetEncoder(
        base_dim=64, n_qubits=4, n_layers=2
    ).to(device)
    hybrid_4q.load_state_dict(state_4q, strict=True)
    hybrid_4q.eval()

    hybrid_6q = QDSNetEncoder(
        base_dim=64, n_qubits=6, n_layers=2
    ).to(device)
    hybrid_6q.load_state_dict(state_6q, strict=True)
    hybrid_6q.eval()

    decoder = DSNet.Decoder().to(device)
    decoder.load_state_dict(decoder_state, strict=True)
    decoder.eval()
    for parameter in decoder.parameters():
        parameter.requires_grad_(False)

    models = {
        "Classical": classical,
        "4 Qubit": hybrid_4q,
        "6 Qubit": hybrid_6q,
    }
    metadata = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "checkpoint_selection": checkpoint_selection,
        "quantum_parameters": {"4 Qubit": 24, "6 Qubit": 36},
    }
    return device, models, decoder, metadata


# ---------------------------------------------------------------------
# IMAGE INFERENCE
# ---------------------------------------------------------------------

def _decoder_forward(encoder, decoder, patch: torch.Tensor) -> torch.Tensor:
    """
    QDSNetEncoder / DSNet.Encoder produce encoder features.
    The DSNet decoder consumes those features.
    """
    features = encoder(patch)

    if isinstance(features, (tuple, list)):
        try:
            prediction = decoder(*features)
        except TypeError as first_error:
            # Compatibility fallback for implementations accepting a feature list.
            try:
                prediction = decoder(features)
            except TypeError:
                raise first_error
    elif isinstance(features, dict):
        prediction = decoder(features)
    else:
        prediction = decoder(features)

    if isinstance(prediction, dict):
        for key in ("out", "image", "prediction", "pred"):
            if key in prediction and torch.is_tensor(prediction[key]):
                prediction = prediction[key]
                break

    if isinstance(prediction, (tuple, list)):
        image_tensors = [
            item for item in prediction
            if torch.is_tensor(item) and item.ndim == 4
        ]
        if not image_tensors:
            raise RuntimeError("Decoder không trả về tensor ảnh 4 chiều.")
        prediction = image_tensors[-1]

    if not torch.is_tensor(prediction) or prediction.ndim != 4:
        raise RuntimeError("Đầu ra decoder không có dạng [N,C,H,W].")

    return prediction.clamp(0.0, 1.0)


def _tile_starts(length: int, patch_size: int, stride: int) -> list[int]:
    if length <= patch_size:
        return [0]
    starts = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def choose_method(image, mode):
    if mode == TILE_MODE:
        return "weighted"
    if mode == FULL_MODE:
        return "full"
    w = max(256, ((image.width + 31) // 32) * 32)
    h = max(256, ((image.height + 31) // 32) * 32)
    return "full" if w * h <= FULL_FRAME_LIMIT else "weighted"


@torch.inference_mode()
def dehaze_image(image_rgb, encoder, decoder, device, method="weighted"):
    """Single full frame or tapered weighted overlap; no checkpoint writes."""
    array = np.asarray(image_rgb.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)
    _, _, original_h, original_w = tensor.shape

    if method == "full":
        h = max(PATCH_SIZE, ((original_h + 31) // 32) * 32)
        w = max(PATCH_SIZE, ((original_w + 31) // 32) * 32)
        padded = F.pad(tensor, (0, w-original_w, 0, h-original_h), mode="replicate")
        output = _decoder_forward(encoder, decoder, padded)
        if output.shape != padded.shape:
            raise RuntimeError(f"Full-frame output shape {output.shape} differs from input {padded.shape}. Try Patch mềm.")
    elif method == "weighted":
        pad_h = max(0, PATCH_SIZE - original_h)
        pad_w = max(0, PATCH_SIZE - original_w)
        if pad_h or pad_w:
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="replicate")
        _, _, height, width = tensor.shape
        ys = _tile_starts(height, PATCH_SIZE, PATCH_SIZE - OVERLAP)
        xs = _tile_starts(width, PATCH_SIZE, PATCH_SIZE - OVERLAP)
        window = torch.hann_window(PATCH_SIZE, periodic=False, device=device, dtype=tensor.dtype)
        # Positive floor prevents zero weights at the outer image boundary.
        window = window.clamp_min(0.02)
        weight = (window[:, None] * window[None, :])[None, None]
        output_sum = torch.zeros_like(tensor)
        weight_sum = torch.zeros((1, 1, height, width), dtype=tensor.dtype, device=device)
        for top in ys:
            for left in xs:
                patch = tensor[:, :, top:top+PATCH_SIZE, left:left+PATCH_SIZE]
                restored = _decoder_forward(encoder, decoder, patch)
                if restored.shape != patch.shape:
                    raise RuntimeError(f"Patch output shape {restored.shape} differs from {patch.shape}")
                output_sum[:, :, top:top+PATCH_SIZE, left:left+PATCH_SIZE] += restored * weight
                weight_sum[:, :, top:top+PATCH_SIZE, left:left+PATCH_SIZE] += weight
        output = output_sum / weight_sum.clamp_min(1e-8)
    else:
        raise ValueError(f"Unknown inference method: {method}")
    output = output[:, :, :original_h, :original_w]
    return np.clip(output.squeeze(0).permute(1, 2, 0).cpu().numpy(), 0, 1)


def to_pil(array: np.ndarray) -> Image.Image:
    array_u8 = np.clip(array * 255.0, 0, 255).round().astype(np.uint8)
    return Image.fromarray(array_u8, mode="RGB")


# ---------------------------------------------------------------------
# METRICS AND COMPARISON
# ---------------------------------------------------------------------

def calculate_metrics(reference: Image.Image, prediction: np.ndarray) -> dict[str, float]:
    """
    Full-resolution RGB PSNR/SSIM, float range [0,1].
    Prefer the project's own metrics.metrics functions so the app follows
    the same metric implementation as the existing evaluation scripts.
    Fall back to scikit-image if the project metric module is unavailable.
    """
    ref = np.asarray(reference.convert("RGB"), dtype=np.float32) / 255.0
    pred = np.asarray(prediction, dtype=np.float32)
    if ref.shape != pred.shape:
        raise ValueError(
            "Ảnh clear tham chiếu và ảnh kết quả phải có cùng kích thước."
        )

    ref_tensor = torch.from_numpy(ref).permute(2, 0, 1).unsqueeze(0)
    pred_tensor = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0)

    try:
        from metrics.metrics import psnr as project_psnr, ssim as project_ssim

        p_value = project_psnr(pred_tensor, ref_tensor)
        s_value = project_ssim(pred_tensor, ref_tensor)

        if torch.is_tensor(p_value):
            p_value = p_value.detach().cpu().mean().item()
        if torch.is_tensor(s_value):
            s_value = s_value.detach().cpu().mean().item()

        return {"PSNR": float(p_value), "SSIM": float(s_value)}

    except (ImportError, TypeError, ValueError, RuntimeError, AttributeError):
        from skimage.metrics import (
            peak_signal_noise_ratio,
            structural_similarity,
        )

        return {
            "PSNR": float(
                peak_signal_noise_ratio(ref, pred, data_range=1.0)
            ),
            "SSIM": float(
                structural_similarity(
                    ref, pred, data_range=1.0, channel_axis=2
                )
            ),
        }


def percentage_change(value: float, baseline: float) -> float:
    if baseline == 0:
        return float("nan")
    return (value - baseline) / abs(baseline) * 100.0


def format_change(value: float) -> str:
    if not np.isfinite(value):
        return "N/A"
    arrow = "↑" if value > 0 else ("↓" if value < 0 else "→")
    return f"{value:+.2f}% {arrow}"


def make_comparison_rows(metric_values: dict[str, dict[str, float]]) -> pd.DataFrame:
    baseline = metric_values["Classical"]
    rows = []
    for model_name in ("Classical", "4 Qubit", "6 Qubit"):
        values = metric_values[model_name]
        if model_name == "Classical":
            psnr_delta = 0.0
            ssim_delta = 0.0
        else:
            psnr_delta = percentage_change(values["PSNR"], baseline["PSNR"])
            ssim_delta = percentage_change(values["SSIM"], baseline["SSIM"])

        rows.append({
            "Mô hình": model_name,
            "PSNR (dB)": values["PSNR"],
            "SSIM": values["SSIM"],
            "PSNR so với Classical": (
                "Mốc chuẩn" if model_name == "Classical"
                else format_change(psnr_delta)
            ),
            "SSIM so với Classical": (
                "Mốc chuẩn" if model_name == "Classical"
                else format_change(ssim_delta)
            ),
            "Δ PSNR (%)": psnr_delta,
            "Δ SSIM (%)": ssim_delta,
        })
    return pd.DataFrame(rows)


def image_bytes(image: Image.Image, image_format: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


# ---------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------

with st.sidebar:
    st.markdown("## ⚙️ Cấu hình")
    checkpoint_selection = st.selectbox(
        "Checkpoint Quantum",
        ["Best PSNR", "Best SSIM"],
        index=0,
        help="Chọn cùng tiêu chí checkpoint cho cả 4-Qubit và 6-Qubit.",
    )
    st.caption(
        "Classical sử dụng checkpoint Sen_Best_PSNR.pth hiện có."
    )
    st.divider()
    st.markdown("### 🧠 Kiến trúc")
    st.write("**Classical:** DSNet Encoder + Teacher Decoder")
    st.write("**4 Qubit:** 4 qubits · 2 variational layers · 24 tham số")
    st.write("**6 Qubit:** 6 qubits · 2 variational layers · 36 tham số")
    st.divider()
    st.markdown("### 🧩 Xử lý ảnh")
    inference_mode = st.selectbox("Phương pháp inference", [AUTO_MODE, FULL_MODE, TILE_MODE],
        help="Toàn ảnh tránh đường nối patch. Patch mềm tiết kiệm VRAM và giảm đường nối bằng trọng số Hann.")
    st.write(f"Patch: **{PATCH_SIZE} × {PATCH_SIZE}** · Overlap: **{OVERLAP} px**")
    st.caption("Tự động: toàn ảnh nếu kích thước sau padding không quá 1 megapixel; nếu lớn hơn hoặc CUDA hết bộ nhớ, chạy patch mềm cho cả 3 mô hình.")
    st.caption("Ứng dụng chỉ inference, không huấn luyện và không ghi đè checkpoint.")


# ---------------------------------------------------------------------
# INPUT AREA
# ---------------------------------------------------------------------

left_input, right_input = st.columns([1.15, 1])

with left_input:
    st.markdown("### 1. Ảnh sương đầu vào")
    hazy_file = st.file_uploader(
        "Tải ảnh bị sương mù",
        type=ALLOWED_IMAGE_TYPES,
        key="hazy_upload",
    )

with right_input:
    st.markdown("### 2. Ảnh clear tham chiếu (không bắt buộc)")
    clear_file = st.file_uploader(
        "Tải ảnh gốc không có sương để tính PSNR / SSIM",
        type=ALLOWED_IMAGE_TYPES,
        key="clear_upload",
    )

hazy_image = None
clear_image = None
hazy_bytes = None

if hazy_file is not None:
    hazy_bytes = hazy_file.getvalue()
    hazy_image = Image.open(io.BytesIO(hazy_bytes)).convert("RGB")
    st.image(
        hazy_image,
        caption=f"Ảnh đầu vào · {hazy_image.width} × {hazy_image.height}",
        use_container_width=True,
    )

if clear_file is not None:
    clear_image = Image.open(io.BytesIO(clear_file.getvalue())).convert("RGB")
    st.caption(
        f"Ảnh clear tham chiếu: {clear_image.width} × {clear_image.height}"
    )

run_button = st.button(
    "🚀 Khử sương bằng cả 3 mô hình",
    type="primary",
    use_container_width=True,
    disabled=(hazy_image is None),
)

if run_button and hazy_image is not None:
    try:
        device, models, decoder, metadata = load_models(checkpoint_selection)

        st.info(
            f"Thiết bị: **{metadata['device']}** · "
            f"GPU: **{metadata['gpu']}** · "
            f"Checkpoint Quantum: **{checkpoint_selection}**"
        )

        predictions: dict[str, np.ndarray] = {}
        inference_times: dict[str, float] = {}

        progress = st.progress(0, text="Đang chuẩn bị mô hình...")
        model_order = ["Classical", "4 Qubit", "6 Qubit"]

        method = choose_method(hazy_image, inference_mode)
        def run_all(method):
            predictions.clear()
            inference_times.clear()
            for index, model_name in enumerate(model_order):
                progress.progress(index / len(model_order), text=f"Đang chạy {model_name} ({method})...")
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start_time = time.perf_counter()
                predictions[model_name] = dehaze_image(hazy_image, models[model_name], decoder, device, method)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                inference_times[model_name] = time.perf_counter() - start_time

        retry_weighted = False
        try:
            run_all(method)
        except torch.cuda.OutOfMemoryError:
            if method != "full" or inference_mode != AUTO_MODE:
                raise
            retry_weighted = True
        if retry_weighted:
            predictions.clear()
            torch.cuda.empty_cache()
            method = "weighted"
            st.warning("CUDA hết bộ nhớ khi xử lý toàn ảnh; chạy lại cả 3 mô hình bằng patch mềm.")
            run_all(method)

        progress.progress(1.0, text="Hoàn tất khử sương!")

        result_hash = hashlib.sha256(hazy_bytes).hexdigest()
        st.session_state["qmdst_results"] = {
            "input_hash": result_hash,
            "inference_mode": inference_mode,
            "method": method,
            "checkpoint_selection": checkpoint_selection,
            "predictions": predictions,
            "inference_times": inference_times,
            "metadata": metadata,
        }
        st.success("Đã chạy xong cả ba mô hình. Checkpoint gốc được giữ nguyên.")

    except Exception as exc:
        st.error(f"Không thể chạy inference: {exc}")
        st.exception(exc)


# ---------------------------------------------------------------------
# RESULTS
# ---------------------------------------------------------------------

saved = st.session_state.get("qmdst_results")
current_hash = (
    hashlib.sha256(hazy_bytes).hexdigest()
    if hazy_bytes is not None else None
)

if saved and current_hash == saved["input_hash"]:
    if checkpoint_selection != saved["checkpoint_selection"] or inference_mode != saved.get("inference_mode"):
        st.warning(
            "Bạn vừa đổi checkpoint hoặc phương pháp inference. Nhấn nút chạy lại để tạo kết quả "
            "tương ứng với lựa chọn mới."
        )
    else:
        predictions = saved["predictions"]
        inference_times = saved["inference_times"]

        st.divider()
        st.markdown("## 🖼️ Kết quả khử sương")
        st.caption("Phương pháp thực tế: " + ("Toàn ảnh" if saved["method"] == "full" else "Patch mềm Hann, overlap 128 px") + ". Thời gian từng lần chạy chỉ để tham khảo, không phải benchmark đo lặp.")

        display_columns = st.columns(4, gap="medium")
        display_items = [
            ("Ảnh sương đầu vào", hazy_image, None),
            ("Classical", to_pil(predictions["Classical"]), "Mốc chuẩn"),
            ("4 Qubit", to_pil(predictions["4 Qubit"]), "24 quantum parameters"),
            ("6 Qubit", to_pil(predictions["6 Qubit"]), "36 quantum parameters"),
        ]

        for col, (title, image, note) in zip(display_columns, display_items):
            with col:
                st.markdown(f'<div class="model-title">{title}</div>', unsafe_allow_html=True)
                st.image(image, use_container_width=True)
                if note:
                    st.caption(note)
                if title in inference_times:
                    st.caption(f"Thời gian: {inference_times[title]:.3f} giây")

        st.markdown("### ⬇️ Tải ảnh kết quả")
        download_cols = st.columns(3)
        for col, model_name in zip(download_cols, ("Classical", "4 Qubit", "6 Qubit")):
            with col:
                pil_output = to_pil(predictions[model_name])
                st.download_button(
                    f"Tải ảnh {model_name}",
                    data=image_bytes(pil_output),
                    file_name=f"QMDST_{model_name.replace(' ', '_')}.png",
                    mime="image/png",
                    use_container_width=True,
                )

        # Actual image metrics if a clear reference was supplied.
        actual_metrics = None
        if clear_image is not None:
            if clear_image.size != hazy_image.size:
                st.warning(
                    "Ảnh clear tham chiếu và ảnh sương không cùng kích thước. "
                    "Để tránh tính chỉ số trên hai ảnh không tương ứng, ứng dụng "
                    "không tự động kéo giãn ảnh tham chiếu."
                )
            else:
                try:
                    actual_metrics = {
                        name: calculate_metrics(clear_image, predictions[name])
                        for name in ("Classical", "4 Qubit", "6 Qubit")
                    }
                except Exception as exc:
                    st.error(f"Không tính được PSNR / SSIM: {exc}")

        st.divider()
        st.markdown("## 📊 So sánh PSNR và SSIM")

        if actual_metrics is not None:
            metric_values = actual_metrics
            st.success(
                "Đang hiển thị chỉ số tính trực tiếp trên ảnh bạn vừa tải lên "
                "và ảnh clear tham chiếu."
            )
            metric_source_label = "Ảnh hiện tại"
        else:
            metric_values = VALIDATION_BENCHMARKS[checkpoint_selection]
            st.info(
                "Chưa có ảnh clear tham chiếu cùng kích thước. Bảng dưới sử dụng "
                "benchmark validation đã đo trước đó trên 175 patches / 5 scenes, "
                "không phải chỉ số riêng của ảnh vừa tải lên."
            )
            metric_source_label = "Validation benchmark"

        comparison = make_comparison_rows(metric_values)

        metric_cols = st.columns(3)
        for col, model_name in zip(
            metric_cols, ("Classical", "4 Qubit", "6 Qubit")
        ):
            with col:
                values = metric_values[model_name]
                st.markdown(f"**{model_name}**")
                st.metric("PSNR (dB)", f"{values['PSNR']:.6f}")
                st.metric("SSIM", f"{values['SSIM']:.6f}")

        st.markdown("### Bảng so sánh với Classical")
        visible_table = comparison[
            [
                "Mô hình",
                "PSNR (dB)",
                "SSIM",
                "PSNR so với Classical",
                "SSIM so với Classical",
            ]
        ].copy()
        st.dataframe(
            visible_table,
            use_container_width=True,
            hide_index=True,
            column_config={
                "PSNR (dB)": st.column_config.NumberColumn(format="%.6f"),
                "SSIM": st.column_config.NumberColumn(format="%.6f"),
            },
        )

        st.caption(
            f"Nguồn chỉ số: {metric_source_label}. "
            "Phần trăm = (giá trị mô hình − Classical) / |Classical| × 100."
        )
        st.caption(
            "Lưu ý: phần trăm PSNR là thay đổi tương đối của giá trị PSNR tính bằng dB, "
            "không đồng nghĩa với phần trăm giảm sai số MSE."
        )

        # Charts
        try:
            import plotly.express as px

            chart_left, chart_right = st.columns(2)
            chart_df = pd.DataFrame([
                {"Mô hình": name, "Chỉ số": "PSNR (dB)", "Giá trị": metric_values[name]["PSNR"]}
                for name in ("Classical", "4 Qubit", "6 Qubit")
            ] + [
                {"Mô hình": name, "Chỉ số": "SSIM", "Giá trị": metric_values[name]["SSIM"]}
                for name in ("Classical", "4 Qubit", "6 Qubit")
            ])

            with chart_left:
                psnr_df = chart_df[chart_df["Chỉ số"] == "PSNR (dB)"]
                fig_psnr = px.bar(
                    psnr_df,
                    x="Mô hình",
                    y="Giá trị",
                    color="Mô hình",
                    text_auto=".4f",
                    title="So sánh PSNR",
                )
                fig_psnr.update_layout(
                    showlegend=False,
                    yaxis_title="PSNR (dB)",
                    xaxis_title="",
                    margin=dict(l=10, r=10, t=55, b=10),
                )
                st.plotly_chart(fig_psnr, use_container_width=True)

            with chart_right:
                ssim_df = chart_df[chart_df["Chỉ số"] == "SSIM"]
                fig_ssim = px.bar(
                    ssim_df,
                    x="Mô hình",
                    y="Giá trị",
                    color="Mô hình",
                    text_auto=".4f",
                    title="So sánh SSIM",
                )
                fig_ssim.update_layout(
                    showlegend=False,
                    yaxis_title="SSIM",
                    xaxis_title="",
                    yaxis=dict(range=[0, 1]),
                    margin=dict(l=10, r=10, t=55, b=10),
                )
                st.plotly_chart(fig_ssim, use_container_width=True)

        except ImportError:
            st.caption("Cài plotly để hiển thị biểu đồ so sánh.")

        # Per-model percentage deltas.
        baseline = metric_values["Classical"]
        delta_rows = []
        for name in ("4 Qubit", "6 Qubit"):
            p = percentage_change(metric_values[name]["PSNR"], baseline["PSNR"])
            s = percentage_change(metric_values[name]["SSIM"], baseline["SSIM"])
            delta_rows.append({
                "Mô hình": name,
                "PSNR so với Classical": format_change(p),
                "SSIM so với Classical": format_change(s),
            })

        st.markdown("### 🔎 Mức tăng / giảm so với Classical")
        st.dataframe(
            pd.DataFrame(delta_rows),
            use_container_width=True,
            hide_index=True,
        )

        # Package outputs for one-click download.
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(
                "input_hazy.png",
                image_bytes(hazy_image),
            )
            for name in ("Classical", "4 Qubit", "6 Qubit"):
                archive.writestr(
                    f"{name.replace(' ', '_')}.png",
                    image_bytes(to_pil(predictions[name])),
                )
            archive.writestr(
                "comparison.csv",
                comparison.to_csv(index=False).encode("utf-8-sig"),
            )
            archive.writestr(
                "checkpoint_selection.txt",
                (
                    f"Quantum checkpoint selection: {checkpoint_selection}\n"
                    f"Metrics source: {metric_source_label}\n"
                    f"Inference method: {saved['method']}\n"
                    f"Device: {saved['metadata']['device']}\n"
                    f"GPU: {saved['metadata']['gpu']}\n"
                ).encode("utf-8"),
            )

        st.download_button(
            "📦 Tải toàn bộ kết quả (ảnh + bảng CSV)",
            data=zip_buffer.getvalue(),
            file_name="QMDST_3_Model_Comparison.zip",
            mime="application/zip",
            use_container_width=True,
        )

else:
    st.markdown(
        """
        <div class="section-card">
          <h3 style="color:#12345c;margin-top:0">Cách sử dụng</h3>
          <ol>
            <li>Tải lên một ảnh bị sương mù.</li>
            <li>(Không bắt buộc) Tải ảnh clear tương ứng để tính PSNR và SSIM trực tiếp.</li>
            <li>Chọn checkpoint Best PSNR hoặc Best SSIM.</li>
            <li>Nhấn <b>Khử sương bằng cả 3 mô hình</b>.</li>
            <li>Xem ba ảnh đầu ra, bảng chỉ số, phần trăm tăng/giảm và tải kết quả.</li>
          </ol>
          <p class="muted">
            Nếu không có ảnh clear tham chiếu, ứng dụng vẫn khử sương bình thường
            và hiển thị benchmark validation đã có; không tự bịa PSNR / SSIM cho
            ảnh đầu vào.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()
st.caption(
    "Q-MDST Research · Inference only · Shared frozen Teacher Decoder · "
    "Classical / 4-Qubit / 6-Qubit"
)
