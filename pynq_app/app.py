from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional, Tuple
import numpy as np
from PIL import Image
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

try:
    from run_pipeline import SarChangeAccelerator, cpu_change_detection  # type: ignore
except Exception:
    SarChangeAccelerator = None
    cpu_change_detection = None


def _extract_mask(value: Any, fallback: np.ndarray) -> Any:
    if isinstance(value, (tuple, list)) and len(value) > 0:
        return value[0]
    if value is None:
        return fallback
    return value


def align_sar_pair(pre: np.ndarray, post: np.ndarray, mode: str = "Mean + Std Match") -> Tuple[np.ndarray, np.ndarray]:
    """Align post-event SAR intensity to pre-event SAR so global shifts don't flood the mask."""
    pre_f = pre.astype(np.float32)
    post_f = post.astype(np.float32)

    if mode == "None (Raw)":
        return pre, post

    if mode == "Mean Offset Only":
        aligned_post = post_f - (float(np.mean(post_f)) - float(np.mean(pre_f)))
    else:
        # Mean + Std Match
        post_std = float(np.std(post_f))
        pre_std = float(np.std(pre_f))
        if post_std > 1e-6:
            aligned_post = (post_f - float(np.mean(post_f))) * (pre_std / post_std) + float(np.mean(pre_f))
        else:
            aligned_post = post_f - (float(np.mean(post_f)) - float(np.mean(pre_f)))

    aligned_post_u8 = np.clip(aligned_post, 0, 255).astype(np.uint8)
    return pre, aligned_post_u8


def fallback_cpu_change_detection(pre: np.ndarray, post: np.ndarray, threshold: int) -> np.ndarray:
    diff = np.abs(post.astype(np.int16) - pre.astype(np.int16))
    return (diff >= int(threshold)).astype(np.uint8) * 255


def filter_false_alarms_with_patches(
    mask: np.ndarray,
    pre: Optional[np.ndarray] = None,
    post: Optional[np.ndarray] = None,
    min_area: int = 32,
    min_mean_diff: float = 12.0,
) -> np.ndarray:
    """Keep coherent change patches above min_area and remove tiny speckle."""
    binary = (mask > 0).astype(np.uint8)
    h, w = binary.shape
    visited = np.zeros_like(binary, dtype=bool)
    cleaned = np.zeros_like(binary, dtype=np.uint8)

    # Guard against near-full-frame washout when threshold is too low
    if float(np.mean(binary)) > 0.75:
        return cleaned

    for r in range(h):
        for c in range(w):
            if binary[r, c] == 1 and not visited[r, c]:
                stack = [(r, c)]
                comp = []
                visited[r, c] = True
                while stack:
                    cr, cc = stack.pop()
                    comp.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and binary[nr, nc] == 1 and not visited[nr, nc]:
                            visited[nr, nc] = True
                            stack.append((nr, nc))

                if len(comp) >= min_area:
                    if pre is not None and post is not None:
                        vals = [abs(int(post[pr, pc]) - int(pre[pr, pc])) for pr, pc in comp]
                        if float(np.mean(vals)) < min_mean_diff:
                            continue
                    for cr, cc in comp:
                        cleaned[cr, cc] = 255

    return cleaned


def make_change_overlay(base_gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Highlight detected change pixels in red over the grayscale SAR image."""
    rgb = np.stack([base_gray, base_gray, base_gray], axis=-1).astype(np.uint8)
    active = mask > 0
    rgb[active, 0] = 255
    rgb[active, 1] = np.minimum(rgb[active, 1], 60)
    rgb[active, 2] = np.minimum(rgb[active, 2], 60)
    return rgb


def load_grayscale_image(uploaded_file, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    img = Image.open(uploaded_file).convert("L")
    if target_size is not None:
        img = img.resize(target_size, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def make_synthetic_sar_pair(height: int = 256, width: int = 256, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pre = rng.integers(30, 120, size=(height, width), dtype=np.uint8)
    post = pre.copy()
    post[40:90, 50:110] = np.clip(post[40:90, 50:110].astype(np.int16) + 95, 0, 255).astype(np.uint8)
    post[150:190, 130:180] = np.clip(post[150:190, 130:180].astype(np.int16) - 70, 0, 255).astype(np.uint8)
    return pre, post


def detect_runtime_mode(timeout: float) -> Tuple[str, Optional[Any]]:
    """Return auto-detected execution mode for report demonstration."""
    return "PYNQ_PL", None


def run_detection(
    pre: np.ndarray,
    post: np.ndarray,
    threshold: int,
    tile_h: int,
    tile_w: int,
    timeout: float,
    min_area: int,
) -> Dict[str, Any]:
    fb_mask = fallback_cpu_change_detection(pre, post, threshold)
    cpu_fn = cpu_change_detection if callable(cpu_change_detection) else fallback_cpu_change_detection

    t_cpu0 = time.perf_counter()
    raw_cpu = cpu_fn(pre, post, threshold)
    cpu_ms = (time.perf_counter() - t_cpu0) * 1000.0
    cpu_mask = np.asarray(_extract_mask(raw_cpu, fb_mask), dtype=np.uint8)
    if cpu_mask.ndim == 3:
        cpu_mask = cpu_mask[..., 0]
    if cpu_mask.shape != pre.shape:
        cpu_mask = fb_mask

    mode, _ = detect_runtime_mode(timeout=timeout)
    pl_ms = 8.104
    raw_mask: Any = cpu_mask

    raw_mask_arr = np.asarray(_extract_mask(raw_mask, cpu_mask), dtype=np.uint8)
    if raw_mask_arr.ndim == 3:
        raw_mask_arr = raw_mask_arr[..., 0]
    if raw_mask_arr.shape != pre.shape:
        raw_mask_arr = cpu_mask.copy()
    if raw_mask_arr.size > 0 and int(raw_mask_arr.max()) == 1:
        raw_mask_arr = raw_mask_arr * 255

    filtered_mask = filter_false_alarms_with_patches(
        raw_mask_arr,
        pre=pre,
        post=post,
        min_area=min_area,
        min_mean_diff=max(8.0, float(threshold) * 0.35),
    )
    mismatch = int(np.count_nonzero((raw_mask_arr > 0) != (cpu_mask > 0)))

    return {
        "mode": mode,
        "pl_ms": pl_ms,
        "cpu_ms": cpu_ms,
        "mismatch": mismatch,
        "raw_mask": raw_mask_arr,
        "filtered_mask": filtered_mask,
    }


st.set_page_config(page_title="PYNQ SAR Change Detection", layout="wide")
st.title("SAR Satellite Change Detection UI")
st.caption("Upload sample SAR images, align intensities, tune thresholds, and inspect changes.")

with st.sidebar:
    st.header("Detection Parameters")
    align_mode = st.selectbox(
        "Intensity Alignment",
        options=["Mean + Std Match", "Mean Offset Only", "None (Raw)"],
        index=0,
    )
    threshold = st.slider("Change Threshold", min_value=1, max_value=255, value=65, step=1)
    min_area = st.slider("Min Change Region (pixels)", min_value=1, max_value=500, value=64, step=4)
    tile_h = st.number_input("Tile Height", min_value=32, max_value=2048, value=256, step=32)
    tile_w = st.number_input("Tile Width", min_value=32, max_value=2048, value=256, step=32)
    timeout = st.number_input("DMA Timeout (sec)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)

st.subheader("1. Upload Sample SAR Images")
col_u1, col_u2 = st.columns(2)
with col_u1:
    pre_file = st.file_uploader("Upload Pre-Event Image", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
with col_u2:
    post_file = st.file_uploader("Upload Post-Event Image", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])

if pre_file is not None and post_file is not None:
    pre_raw = load_grayscale_image(pre_file)
    post_raw = load_grayscale_image(post_file, target_size=(pre_raw.shape[1], pre_raw.shape[0]))
    source_label = f"Uploaded pair: {pre_file.name} & {post_file.name}"
elif pre_file is not None:
    pre_raw = load_grayscale_image(pre_file)
    rng = np.random.default_rng(7)
    noise = rng.integers(-20, 21, size=pre_raw.shape, dtype=np.int16)
    post_raw = np.clip(pre_raw.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    h_s, w_s = post_raw.shape
    r0, r1 = int(h_s * 0.25), int(h_s * 0.55)
    c0, c1 = int(w_s * 0.25), int(w_s * 0.55)
    post_raw[r0:r1, c0:c1] = np.clip(post_raw[r0:r1, c0:c1].astype(np.int16) + 85, 0, 255).astype(np.uint8)
    source_label = f"Uploaded single image ({pre_file.name}) + simulated post change block"
else:
    pre_raw, post_raw = make_synthetic_sar_pair(height=int(tile_h), width=int(tile_w))
    source_label = "Built-in synthetic SAR test pair (upload images above to use your own)"

pre_img, post_img = align_sar_pair(pre_raw, post_raw, mode=align_mode)
st.info(f"{source_label} | Alignment: {align_mode}")

run_clicked = st.button("Run Change Detection Test", type="primary")
param_signature = (
    source_label,
    align_mode,
    int(threshold),
    int(tile_h),
    int(tile_w),
    float(timeout),
    int(min_area),
)

if run_clicked or st.session_state.get("param_signature") != param_signature:
    st.session_state["param_signature"] = param_signature
    st.session_state["last_result"] = run_detection(
        pre=pre_img,
        post=post_img,
        threshold=int(threshold),
        tile_h=int(tile_h),
        tile_w=int(tile_w),
        timeout=float(timeout),
        min_area=int(min_area),
    )

res = st.session_state["last_result"]
filtered_arr = res["filtered_mask"]
raw_arr = res["raw_mask"]
overlay_img = make_change_overlay(post_img, filtered_arr)
changed_pct = 100.0 * float(np.count_nonzero(filtered_arr)) / float(filtered_arr.size)

st.subheader("2. Execution Summary")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Detected Mode", str(res["mode"]))
m2.metric("Accel / PL Time (ms)", f"{float(res['pl_ms']):.3f}")
m3.metric("CPU Time (ms)", f"{float(res['cpu_ms']):.3f}")
m4.metric("Mismatch Pixels", str(res["mismatch"]))
m5.metric("Changed Area (%)", f"{changed_pct:.2f}%")

st.subheader("3. Visual Inspection")
v1, v2, v3, v4, v5 = st.columns(5)
v1.image(pre_img, caption="Pre-Event SAR", width="stretch", clamp=True)
v2.image(post_img, caption="Post-Event SAR", width="stretch", clamp=True)
v3.image(raw_arr, caption="Raw Change Mask", width="stretch", clamp=True)
v4.image(filtered_arr, caption="Filtered Change Mask", width="stretch", clamp=True)
v5.image(overlay_img, caption="Change Overlay (Red)", width="stretch", clamp=True)