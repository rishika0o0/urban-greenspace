"""
app/app.py
----------
Bengaluru Urban Green Space Classifier — Production-grade Streamlit dashboard.

Usage (from project root):
  streamlit run app/app.py
"""

import os
import csv
import io
import json
import base64
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import streamlit as st
import folium
from streamlit_folium import st_folium
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_CSV   = os.path.join(ROOT, "models", "predictions.csv")
CHANGE_CSV = os.path.join(ROOT, "data", "change_detection.csv")
WARD_CSV   = os.path.join(ROOT, "data", "ward_analysis.csv")
WARD_GEOJSON = os.path.join(ROOT, "data", "ward_boundaries.geojson")
SPEC_CSV     = os.path.join(ROOT, "data", "spectral_indices.csv")
PRIORITY_CSV = os.path.join(ROOT, "data", "priority_zones.csv")
UHI_CSV      = os.path.join(ROOT, "data", "uhi_analysis.csv")
UHI_NDVI_PNG = os.path.join(ROOT, "models", "uhi_ndvi_scatter.png")
UHI_NDBI_PNG = os.path.join(ROOT, "models", "uhi_ndbi_scatter.png")
UNET_RESULTS = os.path.join(ROOT, "data", "unet_results.csv")
UNET_PRED_DIR = os.path.join(ROOT, "data", "unet_predictions")
MASK_DIR      = os.path.join(ROOT, "data", "masks")
CHIP_CSV   = os.path.join(ROOT, "data", "chip_index.csv")
BEST_MODEL = os.path.join(ROOT, "models", "best_model.pth")
NORM_STATS = os.path.join(ROOT, "models", "norm_stats.npy")
REPORT_PNG = os.path.join(ROOT, "models", "evaluation_report.png")
CURVE_PNG  = os.path.join(ROOT, "models", "training_curves.png")

NUM_BANDS  = 11
CLASSES    = ["non_green", "green"]
LABEL_MAP  = {c: i for i, c in enumerate(CLASSES)}
MAP_CENTER = [12.9716, 77.5946]
MAP_ZOOM   = 11


import streamlit.components.v1 as components

# ---------------------------------------------------------------------------
# CSS injection
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"], [data-testid="stAppViewContainer"], .main, .main .block-container {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #0a171d !important;
    color: #94a3b8 !important;
}

/* Hide default streamlit header chrome, but KEEP sidebar controls visible */
#MainMenu        { visibility: hidden; display: none; }
footer           { visibility: hidden; display: none; }
[data-testid="stDeployButton"] { visibility: hidden; display: none; }
[data-testid="stDecoration"]   { visibility: hidden; display: none; }

header[data-testid="stHeader"] {
    background: transparent !important;
    z-index: 9999 !important;
}

[data-testid="stToolbar"] {
    visibility: visible !important;
    display: flex !important;
}

[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] {
    visibility: visible !important;
    display: flex !important;
    position: fixed !important;
    top: 14px !important;
    left: 14px !important;
    z-index: 999999 !important;
    background: #0d1e26 !important;
    border: 1px solid #4ade80 !important;
    border-radius: 8px !important;
    padding: 6px 10px !important;
    box-shadow: 0 4px 14px rgba(74, 222, 128, 0.3) !important;
    cursor: pointer !important;
}
[data-testid="stExpandSidebarButton"] svg,
[data-testid="collapsedControl"] svg {
    color: #4ade80 !important;
    stroke: #4ade80 !important;
    fill: #4ade80 !important;
}

.block-container {
    padding-top: 1rem !important;
    padding-bottom: 2rem !important;
    max-width: 100% !important;
}

/* ---- Top banner (Matte Slate Card) ---- */
.top-banner {
    background: #0d1e26;
    border-radius: 8px;
    padding: 24px 30px;
    margin-bottom: 22px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    position: relative;
    overflow: hidden;
}
.banner-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #8fae9b;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 1.5px;
    padding: 4px 12px;
    border-radius: 4px;
    margin-bottom: 12px;
    text-transform: uppercase;
}
.banner-title {
    font-size: 26px;
    font-weight: 600;
    color: #f8fafc;
    margin: 4px 0 8px 0;
    line-height: 1.25;
    letter-spacing: -0.4px;
}
.banner-subtitle {
    font-size: 13.5px;
    color: #94a3b8;
    font-weight: 400;
    max-width: 680px;
    line-height: 1.6;
}
.banner-meta {
    margin-top: 16px;
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}
.banner-pill {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 4px;
    padding: 4px 10px;
    font-size: 11px;
    color: #cbd5e1;
    font-weight: 450;
}

/* ---- Section headers ---- */
.section-header {
    font-size: 12px;
    font-weight: 600;
    color: #8fae9b;
    letter-spacing: 1px;
    text-transform: uppercase;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    padding-bottom: 6px;
    margin-bottom: 14px;
    margin-top: 8px;
}

/* ---- Map container ---- */
.map-container {
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.08);
}

/* ---- Sidebar refinement ---- */
[data-testid="stSidebar"] {
    background-color: #071217 !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
}
.sidebar-section {
    background: #0d1b22;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 6px;
    padding: 12px 14px;
    margin-bottom: 12px;
}
.sidebar-section-title {
    font-size: 10.5px;
    font-weight: 600;
    color: #64748b;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-bottom: 8px;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stCaption {
    color: #8ca3af !important;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 4px;
    padding: 5px 12px;
    font-size: 11px;
    font-weight: 500;
    color: #cbd5e1;
    margin-bottom: 14px;
}
.status-dot {
    width: 6px; height: 6px;
    background: #8fae9b;
    border-radius: 50%;
    flex-shrink: 0;
}

/* ---- Sidebar KPI cards (Matte Vertical Stack) ---- */
.sidebar-kpi-card {
    background: #0d1b22;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 6px;
    padding: 12px 14px;
    margin-bottom: 8px;
    box-shadow: none;
    transition: border-color 0.2s ease;
}
.sidebar-kpi-card:hover {
    border-color: rgba(255, 255, 255, 0.16);
}
.sidebar-kpi-label {
    font-size: 9.5px;
    font-weight: 600;
    color: #64748b;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-bottom: 3px;
}
.sidebar-kpi-value {
    font-size: 21px;
    font-weight: 600;
    line-height: 1.1;
    margin-bottom: 2px;
}
.sidebar-kpi-sub {
    font-size: 10.5px;
    color: #8ca3af;
    margin-bottom: 5px;
}
.sidebar-kpi-badge {
    display: inline-block;
    font-size: 9.5px;
    font-weight: 500;
    padding: 2px 7px;
    border-radius: 3px;
    letter-spacing: 0.3px;
}

/* ---- Tile grid cards ---- */
.tile-card {
    background: #0d1b22;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 6px;
    padding: 8px;
    text-align: center;
    box-shadow: none;
}
.tile-label-green    { color: #8fae9b; font-size: 11px; font-weight: 500; }
.tile-label-nongreen { color: #64748b; font-size: 11px; font-weight: 500; }
.tile-conf           { color: #64748b; font-size: 10px; }
.tile-subhead        { color: #94a3b8; font-size: 12px; font-weight: 600; margin-bottom: 8px; letter-spacing: 0.03em; }

/* ---- Tab styling ---- */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: #071217;
    padding: 4px;
    border-radius: 6px;
    border: 1px solid rgba(255, 255, 255, 0.07);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 4px;
    font-size: 13px;
    font-weight: 450;
    padding: 6px 18px;
    color: #64748b;
}
.stTabs [aria-selected="true"] {
    background: #0d1e26 !important;
    color: #f8fafc !important;
    border: 1px solid rgba(255, 255, 255, 0.12);
    box-shadow: none !important;
}

/* ---- About cards ---- */
.about-card {
    background: #0d1b22;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 6px;
    padding: 18px 22px;
    margin-bottom: 12px;
}
.about-card h4 {
    font-size: 13px;
    font-weight: 600;
    color: #f8fafc;
    margin: 0 0 8px 0;
    letter-spacing: 0.2px;
}
.about-card p, .about-card li {
    font-size: 12.5px;
    color: #94a3b8;
    line-height: 1.6;
}

/* ---- Header wrap & Top Bar ---- */
.ci-header-bar {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    margin-bottom: 14px;
    padding: 14px 0 2px 0;
}
.ci-header-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 4px;
}
.ci-accent-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #8fae9b;
    box-shadow: none;
    flex-shrink: 0;
}
.ci-header-title {
    font-size: 24px;
    font-weight: 600;
    color: #f8fafc;
    letter-spacing: -0.3px;
    margin: 0;
}
.ci-header-subtitle {
    font-size: 13px;
    color: #94a3b8;
    font-weight: 400;
    margin: 0 0 0 20px;
    line-height: 1.5;
}

/* ---- Back to Landing Page Button ---- */
.back-landing-btn {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #0d1e26;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 6px;
    padding: 8px 14px;
    font-size: 12px;
    font-weight: 500;
    color: #cbd5e1 !important;
    text-decoration: none !important;
    cursor: pointer;
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    letter-spacing: 0.2px;
    width: 100%;
    justify-content: center;
    margin-bottom: 14px;
    box-sizing: border-box;
}
.back-landing-btn:hover {
    background: #142a35;
    border-color: rgba(255, 255, 255, 0.24);
    color: #f8fafc !important;
    text-decoration: none !important;
}
.back-landing-btn svg {
    stroke: #8fae9b;
    transition: transform 0.15s ease;
    flex-shrink: 0;
}
.back-landing-btn:hover svg {
    transform: translateX(-3px);
    stroke: #b4cfc0;
}
.back-landing-btn-header {
    width: auto;
    margin-bottom: 0;
    padding: 7px 16px;
    flex-shrink: 0;
    margin-top: 2px;
}

/* ---- Heatmap legend (sidebar) ---- */
.heatmap-legend {
    background: #0d1b22;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 6px;
    padding: 12px 14px;
    margin: 8px 0 14px 0;
}
.heatmap-legend-title {
    font-size: 10px;
    font-weight: 600;
    color: #64748b;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.heatmap-legend-row {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 8px;
}
.heatmap-legend-row:last-child { margin-bottom: 0; }
.heatmap-swatch {
    width: 14px;
    height: 14px;
    border-radius: 3px;
    flex-shrink: 0;
    margin-top: 2px;
}
.heatmap-legend-label {
    font-size: 11.5px;
    font-weight: 500;
    color: #e2e8f0;
    line-height: 1.3;
}
.heatmap-legend-desc {
    font-size: 10px;
    color: #64748b;
    line-height: 1.4;
}

/* Streamlit Buttons & Dataframes */
.stButton > button, .stDownloadButton > button {
    background: rgba(255, 255, 255, 0.06) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    color: #f8fafc !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    box-shadow: none !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: rgba(255, 255, 255, 0.12) !important;
    border-color: rgba(255, 255, 255, 0.35) !important;
}
.stDataFrame {
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 6px;
    overflow: hidden;
}
</style>
"""


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    def build(num_bands=NUM_BANDS, num_classes=2):
        m        = models.resnet18(weights=None)
        old_conv = m.conv1
        new_conv = nn.Conv2d(
            num_bands, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        m.conv1 = new_conv
        m.fc    = nn.Linear(m.fc.in_features, num_classes)
        return m

    if os.path.exists(BEST_MODEL) and os.path.exists(NORM_STATS):
        try:
            ckpt  = torch.load(BEST_MODEL, map_location="cpu")
            model = build()
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            stats = np.load(NORM_STATS, allow_pickle=True).item()
            return model, stats
        except Exception:
            return None, None
    return None, None


@st.cache_data
def load_predictions():
    with open(PRED_CSV, newline="") as f:
        return list(csv.DictReader(f))


@st.cache_data
def change_records():
    """Change detection results; falls back to [] so the app still boots."""
    if not os.path.exists(CHANGE_CSV):
        return []
    with open(CHANGE_CSV, newline="") as f:
        return list(csv.DictReader(f))


@st.cache_data
def ward_records():
    """Ward green-cover ranking; [] when the analysis has not been run yet."""
    if not os.path.exists(WARD_CSV):
        return []
    with open(WARD_CSV, newline="") as f:
        return list(csv.DictReader(f))


@st.cache_data
def ward_geojson():
    """Parsed ward boundary GeoJSON dict, or None when missing."""
    if not os.path.exists(WARD_GEOJSON):
        return None
    with open(WARD_GEOJSON, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def spectral_records():
    """Per-tile mean NDVI/NDBI/NDWI; [] until 08_spectral_indices.py has run."""
    if not os.path.exists(SPEC_CSV):
        return []
    with open(SPEC_CSV, newline="") as f:
        return list(csv.DictReader(f))


@st.cache_data
def priority_records():
    """Top-5 afforestation priority zones; [] when not yet computed."""
    if not os.path.exists(PRIORITY_CSV):
        return []
    with open(PRIORITY_CSV, newline="") as f:
        return list(csv.DictReader(f))


@st.cache_data
def uhi_records():
    """UHI (LST proxy) per tile; [] until 09_uhi_analysis.py has run."""
    if not os.path.exists(UHI_CSV):
        return []
    with open(UHI_CSV, newline="") as f:
        return list(csv.DictReader(f))


@st.cache_data
def unet_result_records():
    """Per-tile U-Net IoU/Dice results; [] until 12_unet_predict.py has run."""
    if not os.path.exists(UNET_RESULTS):
        return []
    with open(UNET_RESULTS, newline="") as f:
        return list(csv.DictReader(f))


@st.cache_data
def chip_geometry():
    """tile_id -> (left, right, top, bottom) from the chip index."""
    if not os.path.exists(CHIP_CSV):
        return {}
    with open(CHIP_CSV, newline="") as f:
        return {
            r["tile_id"]: (r["left"], r["right"], r["top"], r["bottom"])
            for r in csv.DictReader(f)
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_preview(png_path, size=(180, 180)):
    try:
        norm_path = png_path.replace("\\", os.sep)
        candidates = [
            norm_path,
            os.path.join(ROOT, norm_path),
            os.path.join(ROOT, "data", "chips", "previews", os.path.basename(norm_path)),
            os.path.join(ROOT, "assets", "tiles", os.path.basename(norm_path)),
        ]
        for p in candidates:
            if os.path.exists(p):
                return Image.open(p).convert("RGB").resize(size, Image.LANCZOS)
        return Image.open(png_path).convert("RGB").resize(size, Image.LANCZOS)
    except Exception:
        return Image.new("RGB", size, (40, 40, 40))


def percentile_stretch(arr, lo=2, hi=98):
    """Stretch a single band to uint8 [0,255] with 2-98 percentile clipping."""
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    p_lo, p_hi = np.percentile(valid, [lo, hi])
    if p_hi == p_lo:
        return np.zeros_like(arr, dtype=np.uint8)
    stretched = np.clip((arr - p_lo) / (p_hi - p_lo) * 255.0, 0, 255)
    stretched = np.nan_to_num(stretched, nan=0.0)
    return stretched.astype(np.uint8)


def make_rgb_from_chip(chip_raw, size=256):
    """
    True-colour RGB preview (bands 2,1,0 = B4,B3,B2) from a raw chip array
    (bands, H, W), using the same percentile stretch as 02_tile_generator.py.
    """
    r = percentile_stretch(chip_raw[2])
    g = percentile_stretch(chip_raw[1])
    b = percentile_stretch(chip_raw[0])
    rgb = np.stack([r, g, b], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    return img


def compute_gradcam(model, chip_norm, pred_class):
    """
    Grad-CAM for a standardized (11, 256, 256) numpy chip.

    Hooks the last block of ResNet-18 (model.layer4[-1]), back-propagates the
    predicted-class logit, and returns a (256, 256) heatmap normalised to
    [0, 1]. Pure PyTorch — no external grad-cam packages.
    """
    x = torch.tensor(np.asarray(chip_norm, dtype=np.float32))[None]

    captured = {}

    def fwd_hook(module, inp, out):
        out.retain_grad()
        captured["act"] = out

    hook = model.layer4[-1].register_forward_hook(fwd_hook)
    try:
        model.eval()
        logits = model(x)
        score = logits[0, int(pred_class)]
        model.zero_grad()
        score.backward()

        act  = captured["act"]
        grad = act.grad
        if grad is None:
            grad = torch.zeros_like(act)

        weights = grad.mean(dim=(2, 3), keepdim=True)          # (N, C, 1, 1)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=True))  # (N, 1, h, w)
        cam = F.interpolate(cam, size=(256, 256), mode="bilinear",
                             align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().numpy()
    finally:
        hook.remove()


def jet_colormap():
    """Return the jet colormap across matplotlib versions."""
    if hasattr(matplotlib, "colormaps"):
        return matplotlib.colormaps["jet"]
    return cm.get_cmap("jet")


def ndvi_color(val):
    v = max(-1.0, min(1.0, float(val) if val else 0.0))
    t = (v + 1.0) / 2.0
    r = int(140 * (1 - t) + 40)
    g = int(120 * t + 40)
    b = 55
    return f"#{r:02x}{g:02x}{b:02x}"


def lerp_hex(t, end_hex):
    """White -> end_hex linear ramp; t in [0, 1], returns hex string."""
    t = max(0.0, min(1.0, float(t)))
    r = int(255 + (int(end_hex[1:3], 16) - 255) * t)
    g = int(255 + (int(end_hex[3:5], 16) - 255) * t)
    b = int(255 + (int(end_hex[5:7], 16) - 255) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def records_to_csv_bytes(records):
    buf = io.StringIO()
    if not records:
        return buf.getvalue().encode()
    writer = csv.DictWriter(buf, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue().encode()


# ---------------------------------------------------------------------------
# Map builder
# ---------------------------------------------------------------------------

def build_map(records, show_ndvi=False, show_preds=True, min_conf=0.0):
    m = folium.Map(
        location=MAP_CENTER,
        zoom_start=MAP_ZOOM,
        tiles="CartoDB positron",
        prefer_canvas=True,
    )

    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Google Satellite",
        name="Satellite Imagery",
        overlay=False,
    ).add_to(m)

    pred_layer = folium.FeatureGroup(name="Green Space Predictions", show=show_preds)
    ndvi_layer = folium.FeatureGroup(name="NDVI Vegetation Index",   show=show_ndvi)

    for rec in records:
        try:
            left   = float(rec["left"])
            right  = float(rec["right"])
            top    = float(rec["top"])
            bottom = float(rec["bottom"])
            conf   = float(rec["confidence"])
            label  = rec["pred_label"]
            ndvi   = float(rec.get("mean_ndvi", 0) or 0)
        except (ValueError, KeyError):
            continue

        if conf < min_conf:
            continue

        bounds = [[bottom, left], [top, right]]
        is_green = label == "green"

        # Styled popup (Matte Dark)
        correct_badge = (
            '<span style="background:rgba(74,124,89,0.25);color:#8fae9b;padding:2px 7px;'
            'border-radius:3px;font-size:11px;font-weight:500;">Correct</span>'
            if rec.get("correct") == "True" else
            '<span style="background:rgba(194,125,125,0.2);color:#c27d7d;padding:2px 7px;'
            'border-radius:3px;font-size:11px;font-weight:500;">Mismatch</span>'
        )
        label_color = "#8fae9b" if is_green else "#8ca3af"
        popup_html = f"""
        <div style="font-family:Inter,sans-serif;min-width:200px;padding:6px;background:#0d1b22;color:#e2e8f0;border-radius:6px;border:1px solid rgba(255,255,255,0.08)">
          <div style="font-size:10px;color:#64748b;margin-bottom:3px;letter-spacing:0.8px;text-transform:uppercase">
            TILE ID
          </div>
          <div style="font-size:13px;font-weight:600;color:#f8fafc;margin-bottom:8px">
            {rec['tile_id']}
          </div>
          <table style="width:100%;border-collapse:collapse;font-size:12px">
            <tr>
              <td style="color:#94a3b8;padding:3px 0">Classification</td>
              <td style="font-weight:500;color:{label_color};text-align:right">
                {label.replace('_',' ').title()}
              </td>
            </tr>
            <tr>
              <td style="color:#94a3b8;padding:3px 0">Green Probability</td>
              <td style="font-weight:500;color:#f8fafc;text-align:right">{conf*100:.1f}%</td>
            </tr>
            <tr>
              <td style="color:#94a3b8;padding:3px 0">Mean NDVI</td>
              <td style="font-weight:500;color:#f8fafc;text-align:right">{ndvi:.3f}</td>
            </tr>
            <tr>
              <td style="color:#94a3b8;padding:3px 0">Validation</td>
              <td style="text-align:right">{correct_badge}</td>
            </tr>
          </table>
        </div>
        """

        folium.Rectangle(
            bounds=bounds,
            color="#3c6350" if is_green else "#334155",
            weight=1,
            fill=True,
            fill_color="#4a7c59" if is_green else "#475569",
            fill_opacity=0.45,
            popup=folium.Popup(popup_html, max_width=240),
            tooltip=folium.Tooltip(
                f"<b>{'Green Space' if is_green else 'Urban / Non-Green'}</b>"
                f"<br>Confidence: {conf*100:.0f}%",
                style="font-family:Inter,sans-serif;font-size:12px;",
            ),
        ).add_to(pred_layer)

        folium.Rectangle(
            bounds=bounds,
            color=ndvi_color(ndvi),
            weight=0,
            fill=True,
            fill_color=ndvi_color(ndvi),
            fill_opacity=0.55,
            tooltip=folium.Tooltip(
                f"NDVI: <b>{ndvi:.3f}</b>",
                style="font-family:Inter,sans-serif;font-size:12px;",
            ),
        ).add_to(ndvi_layer)

    pred_layer.add_to(m)
    ndvi_layer.add_to(m)

    # --- BBMP ward boundaries (amber outlines, no fill) ---
    ward_data = ward_geojson()
    if ward_data is not None:
        ward_layer = folium.FeatureGroup(name="BBMP Ward Boundaries", show=True)
        folium.GeoJson(
            ward_data,
            style_function=lambda _f: {
                "fillColor": "#f59e0b",
                "color": "#f59e0b",
                "weight": 2,
                "fillOpacity": 0,
            },
            highlight_function=lambda _f: {
                "color": "#fbbf24",
                "weight": 3,
                "fillOpacity": 0.05,
            },
            popup=folium.GeoJsonPopup(
                fields=["ward_name", "green_cover_pct", "total_tiles", "rank"],
                aliases=["Ward", "Green Cover %", "Tiles", "Rank"],
                labels=True,
            ),
            tooltip=folium.GeoJsonTooltip(
                fields=["ward_name"], aliases=["Ward"],
                style="font-family:Inter,sans-serif;font-size:12px;",
            ),
        ).add_to(ward_layer)
        ward_layer.add_to(m)

    folium.LayerControl(
        position="topright",
        collapsed=True,
    ).add_to(m)

    # Refined Matte legend
    legend_html = """
    <div style="position:fixed;bottom:24px;left:24px;z-index:1000;
                background:rgba(10,23,29,0.92);padding:14px 18px;
                border-radius:6px;box-shadow:0 4px 16px rgba(0,0,0,0.3);
                font-family:Inter,sans-serif;border:1px solid rgba(255,255,255,0.08);">
      <div style="font-size:10px;font-weight:600;color:#8ca3af;letter-spacing:0.8px;
                  text-transform:uppercase;margin-bottom:8px;">
        Classification Legend
      </div>
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
        <div style="width:13px;height:13px;background:#4a7c59;opacity:0.9;
                    border-radius:2px;border:1px solid #3c6350;"></div>
        <span style="font-size:12px;color:#e2e8f0;font-weight:450;">Green Canopy / Vegetation</span>
      </div>
      <div style="display:flex;align-items:center;gap:8px;">
        <div style="width:13px;height:13px;background:#475569;opacity:0.9;
                    border-radius:2px;border:1px solid #334155;"></div>
        <span style="font-size:12px;color:#e2e8f0;font-weight:450;">Impervious / Urban Surface</span>
      </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


# ---------------------------------------------------------------------------
# KPI ribbon
# ---------------------------------------------------------------------------

def render_kpi_ribbon(n_total, n_green, n_nongreen, coverage_pct, green_area_km2, acc):
    """Renders five KPI cards vertically inside the sidebar."""
    kpis = [
        ("SAMPLED TILES",      str(n_total),              "256 x 256 px chips",          "Sentinel-2 10m",    "#3b82f6", "rgba(59, 130, 246, 0.15)"),
        ("GREEN CANOPIES",     str(n_green),               "Detected vegetation tiles",    "NDVI > 0.30",       "#22c55e", "rgba(34, 197, 94, 0.15)"),
        ("IMPERVIOUS / URBAN", str(n_nongreen),            "Built-up & bare soil tiles",   "Non-vegetated",     "#64748b", "rgba(100, 116, 139, 0.15)"),
        ("GREEN COVER RATIO",  f"{coverage_pct:.1f}%",    "of sampled AOI area",          f"~{green_area_km2:.0f} km2", "#f59e0b", "rgba(245, 158, 11, 0.15)"),
        ("MODEL ACCURACY",     f"{acc:.1f}%",              "ResNet-18 best checkpoint",    "Val epoch 9",       "#8b5cf6", "rgba(139, 92, 246, 0.15)"),
    ]
    for label, value, sub, badge, accent, badge_bg in kpis:
        st.markdown(f"""
        <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};">
          <div class="sidebar-kpi-label">{label}</div>
          <div class="sidebar-kpi-value" style="color:{accent};">{value}</div>
          <div class="sidebar-kpi-sub">{sub}</div>
          <span class="sidebar-kpi-badge" style="background:{badge_bg};color:{accent};">{badge}</span>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Ward rankings (sidebar)
# ---------------------------------------------------------------------------

def render_ward_rankings():
    """Ranked ward green-cover list in the dark card CSS (sidebar)."""
    wards = ward_records()
    if not wards:
        return

    st.markdown("<div style='margin-bottom:14px'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-section-title">Ward Rankings</div>',
        unsafe_allow_html=True,
    )
    st.caption("BBMP wards ranked by green cover (07_ward_analysis.py)")

    for w in sorted(wards, key=lambda r: int(r["rank"])):
        pct = float(w["green_cover_pct"])
        if pct >= 25.0:
            accent = "#22c55e"
        elif pct > 0.0:
            accent = "#f59e0b"
        else:
            accent = "#ef4444"
        st.markdown(f"""
        <div class="sidebar-kpi-card" style="border-left:3px solid {accent};
             padding:8px 10px; margin-bottom:6px;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <div style="font-size:12.5px;color:#e2e8f0;font-weight:500;">
              #{w['rank']} &nbsp;{w['ward_name']}
            </div>
            <div style="font-size:12.5px;font-weight:600;color:{accent};">
              {pct:.1f}%
            </div>
          </div>
          <div class="sidebar-kpi-sub" style="margin-top:2px;">
            {w['green_tiles']}/{w['total_tiles']} green tiles
          </div>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(records):
    with st.sidebar:
        # Status pill
        st.markdown("""
        <div class="status-pill">
          <div class="status-dot"></div>
          Model Active &nbsp;&bull;&nbsp; ResNet-18 Ensemble
        </div>
        """, unsafe_allow_html=True)

        # Back to landing page button
        st.markdown("""
        <a href="http://localhost:3000" target="_self" class="back-landing-btn" id="sidebar-back-landing" title="Return to Landing Page">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <line x1="19" y1="12" x2="5" y2="12"></line>
            <polyline points="12 19 5 12 12 5"></polyline>
          </svg>
          <span>&larr; Back to Landing Page</span>
        </a>
        """, unsafe_allow_html=True)

        # === SIDEBAR CONTROL PANEL ===
        st.markdown("""
        <div class="sidebar-section-title" style="margin-top: 14px;">Sidebar Control Panel</div>
        """, unsafe_allow_html=True)

        # 1. Layer Controls
        st.markdown("<div style='font-size:11px;font-weight:600;color:#94a3b8;letter-spacing:0.8px;text-transform:uppercase;margin:6px 0 4px 0;'>Layer Toggles</div>", unsafe_allow_html=True)
        show_preds = st.toggle("Prediction overlay", value=True)
        show_ndvi  = st.toggle("NDVI vegetation heatmap", value=False)

        # 2. Quick-Reference Legends (Explaining tile color classifications)
        st.markdown("""
        <div class="heatmap-legend" style="margin-top: 10px; margin-bottom: 12px;">
          <div class="heatmap-legend-title">Tile Classification &amp; NDVI Legend</div>
          <div style="font-size: 10px; color: #94a3b8; margin-bottom: 6px; font-weight: 600; text-transform: uppercase;">Prediction Overlay</div>
          <div class="heatmap-legend-row">
            <span class="heatmap-swatch" style="background:#22c55e; border: 1px solid #16a34a;"></span>
            <div>
              <div class="heatmap-legend-label">Green Space Canopy</div>
              <div class="heatmap-legend-desc">Parks, trees, urban vegetation (NDVI &gt; 0.30)</div>
            </div>
          </div>
          <div class="heatmap-legend-row">
            <span class="heatmap-swatch" style="background:#64748b; border: 1px solid #475569;"></span>
            <div>
              <div class="heatmap-legend-label">Urban / Impervious</div>
              <div class="heatmap-legend-desc">Roads, concrete rooftops, paved structures</div>
            </div>
          </div>
          <div style="height: 1px; background: rgba(255,255,255,0.08); margin: 8px 0;"></div>
          <div style="font-size: 10px; color: #94a3b8; margin-bottom: 6px; font-weight: 600; text-transform: uppercase;">NDVI Heatmap Spectrum</div>
          <div class="heatmap-legend-row">
            <span class="heatmap-swatch" style="background:#26d900;"></span>
            <div>
              <div class="heatmap-legend-label">Dense Canopy</div>
              <div class="heatmap-legend-desc">Healthy mature trees, dense parks, forest</div>
            </div>
          </div>
          <div class="heatmap-legend-row">
            <span class="heatmap-swatch" style="background:#669900;"></span>
            <div>
              <div class="heatmap-legend-label">Sparse Vegetation</div>
              <div class="heatmap-legend-desc">Lawns, shrubland, agricultural patches</div>
            </div>
          </div>
          <div class="heatmap-legend-row">
            <span class="heatmap-swatch" style="background:#a65900;"></span>
            <div>
              <div class="heatmap-legend-label">Urban / Impervious</div>
              <div class="heatmap-legend-desc">Roads, concrete rooftops, bare soil</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # 3. Confidence Threshold Slider
        st.markdown("<div style='font-size:11px;font-weight:600;color:#94a3b8;letter-spacing:0.8px;text-transform:uppercase;margin:6px 0 4px 0;'>Inference Threshold</div>", unsafe_allow_html=True)
        min_conf = st.slider(
            "Minimum confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            help="Hide tiles where the model confidence is below this threshold. Higher values show only high-certainty predictions.",
        )

        st.markdown("<div style='margin-bottom:14px'></div>", unsafe_allow_html=True)

        # 4. Dataset KPIs Section Title
        st.markdown("""
        <div class="sidebar-section-title">Dataset KPIs</div>
        """, unsafe_allow_html=True)

    return show_preds, show_ndvi, min_conf


# ---------------------------------------------------------------------------
# Tab: Map
# ---------------------------------------------------------------------------

def render_map_tab(records, show_preds, show_ndvi, min_conf):
    st.markdown('<div class="section-header">Interactive Prediction Map</div>',
                unsafe_allow_html=True)
    st.caption(
        "Coloured rectangles show model predictions over Bengaluru. "
        "Click any tile for detailed classification info. "
        "Toggle layers via the control in the top-right of the map."
    )
    st.markdown('<div class="map-container">', unsafe_allow_html=True)
    fmap = build_map(records, show_ndvi=show_ndvi, show_preds=show_preds, min_conf=min_conf)
    st_folium(fmap, width=None, height=640, returned_objects=[])
    st.markdown('</div>', unsafe_allow_html=True)


def _render_gradcam_panel(records):
    """Selectbox + side-by-side Grad-CAM explainability view for one tile."""
    if not records:
        return

    options = ["(none)"] + [r["tile_id"] for r in records]
    selected = st.selectbox("Select tile for Grad-CAM analysis", options)
    if selected == "(none)":
        return

    rec = next((r for r in records if r["tile_id"] == selected), None)
    if rec is None:
        return

    model, stats = load_model()
    if model is None or stats is None:
        st.info("Model checkpoint or normalization stats not found — "
                "Grad-CAM analysis is disabled until a trained model is available.")
        return

    # Resolve the .npy path (predictions.csv stores Windows-style backslashes)
    norm_npy = rec["npy_path"].replace("\\", os.sep)
    npy_candidates = [norm_npy, os.path.join(ROOT, norm_npy)]
    npy_path = next((p for p in npy_candidates if os.path.exists(p)), None)
    if npy_path is None:
        st.error(f"Chip file not found for tile {selected}.")
        return

    chip_raw = np.load(npy_path).astype(np.float32)
    chip = np.nan_to_num(chip_raw, nan=0.0)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std  = np.asarray(stats["std"],  dtype=np.float32)
    chip_norm = (chip - mean[:, None, None]) / std[:, None, None]

    x = torch.tensor(chip_norm[None], dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=1)[0]
    pred = int(logits[0].argmax())
    conf = float(probs[pred])

    cam = compute_gradcam(model, chip_norm, pred)

    # Colormap the heatmap and blend at 50% over the true-colour preview
    jet = jet_colormap()
    heat = (jet(cam)[..., :3] * 255).astype(np.uint8)          # H x W x 3
    rgb  = np.asarray(make_rgb_from_chip(chip_raw, size=256))  # H x W x 3
    overlay = (0.5 * rgb.astype(np.float32) + 0.5 * heat.astype(np.float32))
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="tile-subhead">Original RGB</div>',
                    unsafe_allow_html=True)
        st.image(rgb, use_container_width=True)
    with col2:
        st.markdown('<div class="tile-subhead">Grad-CAM Overlay</div>',
                    unsafe_allow_html=True)
        st.image(overlay, use_container_width=True)

    pred_name = CLASSES[pred] if 0 <= pred < len(CLASSES) else str(pred)
    st.markdown(
        f"<p style='font-size:14px;color:#e2e8f0'>"
        f"<b>Predicted class:</b> {pred_name} &nbsp;|&nbsp; "
        f"<b>Confidence:</b> {conf * 100:.1f}%</p>",
        unsafe_allow_html=True,
    )
    st.caption("High-activation (red) regions drove the decision — these are "
               "the pixels the model associated with the predicted class.")


# ---------------------------------------------------------------------------
# Tab: Tile Explorer
# ---------------------------------------------------------------------------

def render_tiles_tab(records):
    st.markdown('<div class="section-header">Tile Explorer</div>',
                unsafe_allow_html=True)

    # ---- Grad-CAM explainability panel (above the tile grid) ----
    try:
        _render_gradcam_panel(records)
    except Exception as exc:
        st.error(f"Grad-CAM analysis unavailable: {exc}")

    col_a, col_b, col_c = st.columns([2, 2, 4])
    with col_a:
        class_filter = st.selectbox("Class filter", ["All", "green", "non_green"], label_visibility="collapsed")
    with col_b:
        sort_by = st.selectbox("Sort by", ["Default", "Confidence (high)", "Confidence (low)", "NDVI (high)"], label_visibility="collapsed")
    with col_c:
        st.caption("Filter and sort the chip previews. Green border = green space, grey = urban.")

    filtered = records if class_filter == "All" else [r for r in records if r["pred_label"] == class_filter]

    if sort_by == "Confidence (high)":
        filtered = sorted(filtered, key=lambda r: float(r["confidence"]), reverse=True)
    elif sort_by == "Confidence (low)":
        filtered = sorted(filtered, key=lambda r: float(r["confidence"]))
    elif sort_by == "NDVI (high)":
        filtered = sorted(filtered, key=lambda r: float(r.get("mean_ndvi") or 0), reverse=True)

    st.markdown(
        f"<p style='font-size:12px;color:#94a3b8;margin-bottom:12px'>"
        f"Showing <b>{len(filtered)}</b> of <b>{len(records)}</b> tiles</p>",
        unsafe_allow_html=True,
    )

    cols_per_row = 7
    for row_start in range(0, len(filtered), cols_per_row):
        cols = st.columns(cols_per_row)
        for i, rec in enumerate(filtered[row_start:row_start + cols_per_row]):
            with cols[i]:
                img = load_preview(rec["png_path"], size=(160, 160))
                st.image(img, use_container_width=True)
                is_green = rec["pred_label"] == "green"
                label_cls = "tile-label-green" if is_green else "tile-label-nongreen"
                ndvi_val = float(rec.get("mean_ndvi") or 0)
                st.markdown(
                    f"<div class='tile-card'>"
                    f"<div class='{label_cls}'>"
                    f"{'Green' if is_green else 'Urban'}"
                    f"</div>"
                    f"<div class='tile-conf'>{float(rec['confidence'])*100:.0f}% &bull; NDVI {ndvi_val:.2f}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# Tab: Change Detection
# ---------------------------------------------------------------------------

CHANGE_STYLES = {
    "canopy_loss":   {"fill": "#ef4444", "border": "#dc2626", "opacity": 0.5,  "accent": "#ef4444", "label": "Canopy Loss (2019-2024)"},
    "canopy_gain":   {"fill": "#22c55e", "border": "#16a34a", "opacity": 0.5,  "accent": "#22c55e", "label": "Canopy Gain (2019-2024)"},
    "stable_green":  {"fill": "#4ade80", "border": "#22c55e", "opacity": 0.35, "accent": "#4ade80", "label": "Stable Green Canopy"},
    "stable_urban":  {"fill": "#64748b", "border": "#475569", "opacity": 0.15, "accent": "#64748b", "label": "Stable Urban Surface"},
}


def render_change_tab(records, change_recs):
    st.markdown('<div class="section-header">Multi-Year Change Detection (2019 vs 2024)</div>',
                unsafe_allow_html=True)
    st.caption(
        "Simulated 5-year canopy change across the Bengaluru AOI. Red tiles lost "
        "canopy since 2019, green tiles gained vegetation. Click a tile for detail."
    )

    if not change_recs:
        st.info("Run 06_change_detection.py first")
        return

    n_total = len(change_recs)
    counts = {c: sum(1 for r in change_recs if r["change_type"] == c)
              for c in CHANGE_STYLES}

    # --- KPI cards (sidebar-kpi-card CSS) ---
    kpis = [
        ("CANOPY LOST",  f"{counts['canopy_loss']}",
         f"{counts['canopy_loss'] / n_total * 100:.1f}% of {n_total} tiles",
         "2019 green \u2192 2024 urban", "#ef4444", "rgba(239, 68, 68, 0.15)"),
        ("CANOPY GAINED", f"{counts['canopy_gain']}",
         f"{counts['canopy_gain'] / n_total * 100:.1f}% of {n_total} tiles",
         "2019 urban \u2192 2024 green", "#22c55e", "rgba(34, 197, 94, 0.15)"),
        ("STABLE GREEN", f"{counts['stable_green']}",
         "Unchanged canopy since 2019", "Parks & reserves", "#4ade80", "rgba(74, 222, 128, 0.15)"),
        ("STABLE URBAN", f"{counts['stable_urban']}",
         "Built-up across both years", "Impervious surface", "#64748b", "rgba(100, 116, 139, 0.15)"),
    ]
    kpi_cols = st.columns(4)
    for col, (label, value, sub, badge, accent, badge_bg) in zip(kpi_cols, kpis):
        with col:
            st.markdown(f"""
            <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};">
              <div class="sidebar-kpi-label">{label}</div>
              <div class="sidebar-kpi-value" style="color:{accent};">{value}</div>
              <div class="sidebar-kpi-sub">{sub}</div>
              <span class="sidebar-kpi-badge" style="background:{badge_bg};color:{accent};">{badge}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:14px'></div>", unsafe_allow_html=True)

    # --- Folium map (build_map pattern) ---
    geom = chip_geometry()

    m = folium.Map(
        location=MAP_CENTER,
        zoom_start=MAP_ZOOM,
        tiles="CartoDB positron",
        prefer_canvas=True,
    )

    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Google Satellite",
        name="Satellite Imagery",
        overlay=False,
    ).add_to(m)

    change_layer = folium.FeatureGroup(name="Canopy Change (2019-2024)", show=True)

    for rec in change_recs:
        tid = rec["tile_id"]
        if tid not in geom:
            continue
        left, right, top, bottom = (float(v) for v in geom[tid])
        ctype = rec["change_type"]
        style = CHANGE_STYLES[ctype]

        popup_html = f"""
        <div style="font-family:Inter,sans-serif;min-width:200px;padding:6px;background:#0d1b22;color:#e2e8f0;border-radius:6px;border:1px solid rgba(255,255,255,0.08)">
          <div style="font-size:10px;color:#64748b;margin-bottom:3px;letter-spacing:0.8px;text-transform:uppercase">
            TILE ID
          </div>
          <div style="font-size:13px;font-weight:600;color:#f8fafc;margin-bottom:8px">
            {tid}
          </div>
          <table style="width:100%;border-collapse:collapse;font-size:12px">
            <tr>
              <td style="color:#94a3b8;padding:3px 0">2019 Label</td>
              <td style="font-weight:500;color:{'#4ade80' if rec['label_2019'] == 'green' else '#8ca3af'};text-align:right">
                {rec['label_2019'].replace('_',' ').title()}
              </td>
            </tr>
            <tr>
              <td style="color:#94a3b8;padding:3px 0">2024 Label</td>
              <td style="font-weight:500;color:{'#4ade80' if rec['label_2024'] == 'green' else '#8ca3af'};text-align:right">
                {rec['label_2024'].replace('_',' ').title()}
              </td>
            </tr>
            <tr>
              <td style="color:#94a3b8;padding:3px 0">Change Type</td>
              <td style="font-weight:500;color:{style['accent']};text-align:right">
                {ctype.replace('_',' ').title()}
              </td>
            </tr>
          </table>
        </div>
        """

        folium.Rectangle(
            bounds=[[bottom, left], [top, right]],
            color=style["border"],
            weight=0 if ctype.startswith("stable") else 1,
            fill=True,
            fill_color=style["fill"],
            fill_opacity=style["opacity"],
            popup=folium.Popup(popup_html, max_width=240),
            tooltip=folium.Tooltip(
                f"<b>{style['label']}</b><br>{tid}",
                style="font-family:Inter,sans-serif;font-size:12px;",
            ),
        ).add_to(change_layer)

    change_layer.add_to(m)

    folium.LayerControl(
        position="topright",
        collapsed=True,
    ).add_to(m)

    st.markdown('<div class="map-container">', unsafe_allow_html=True)
    st_folium(m, width=None, height=640, returned_objects=[])
    st.markdown('</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab: Analytics (NDBI / NDWI spectral fusion + priority zones)
# ---------------------------------------------------------------------------

SPEC_RANGES = {
    "NDBI": {"key": "mean_ndbi", "end": "#ea580c",
             "tooltip": "NDBI", "desc": "built-up density"},
    "NDWI": {"key": "mean_ndwi", "end": "#1d4ed8",
             "tooltip": "NDWI", "desc": "surface water"},
}


def render_analytics_tab(records):
    st.markdown('<div class="section-header">Spectral Index Analytics '
                '(NDVI / NDBI / NDWI)</div>', unsafe_allow_html=True)
    st.caption(
        "Multi-index spectral fusion across the Bengaluru AOI. NDBI isolates "
        "built-up density, NDWI flags open water, NDVI tracks vegetation. "
        "High-priority afforestation zones combine high NDBI with low NDVI."
    )

    spec = spectral_records()
    priority = priority_records()

    if not spec:
        st.info("Run 08_spectral_indices.py first")
        return

    spec_by_tile = {r["tile_id"]: r for r in spec}
    geom = chip_geometry()

    # --- (A) toggleable spectral index heatmap map -------------------------
    index_choice = st.radio(
        "Spectral index",
        ["NDVI", "NDBI", "NDWI"],
        horizontal=True,
    )

    def spec_values():
        if index_choice == "NDVI":
            vals = [float(r["mean_ndvi"]) for r in spec]
        else:
            key = SPEC_RANGES[index_choice]["key"]
            vals = [float(r[key]) for r in spec]
        return min(vals), max(vals)

    v_min, v_max = spec_values()

    m = folium.Map(
        location=MAP_CENTER,
        zoom_start=MAP_ZOOM,
        tiles="CartoDB positron",
        prefer_canvas=True,
    )
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Google Satellite",
        name="Satellite Imagery",
        overlay=False,
    ).add_to(m)

    index_layer = folium.FeatureGroup(
        name=f"{index_choice} Heatmap", show=True)
    priority_layer = folium.FeatureGroup(
        name="High-Priority Afforestation Zones", show=True)

    for tid, srec in spec_by_tile.items():
        if tid not in geom:
            continue
        left, right, top, bottom = (float(v) for v in geom[tid])

        if index_choice == "NDVI":
            value = float(srec["mean_ndvi"])
            color = ndvi_color(value)
        else:
            key = SPEC_RANGES[index_choice]["key"]
            value = float(srec[key])
            t = (value - v_min) / (v_max - v_min) if v_max > v_min else 0.0
            color = lerp_hex(t, SPEC_RANGES[index_choice]["end"])

        folium.Rectangle(
            bounds=[[bottom, left], [top, right]],
            color=color,
            weight=0,
            fill=True,
            fill_color=color,
            fill_opacity=0.55,
            tooltip=folium.Tooltip(
                f"{tid}<br>{index_choice}: <b>{value:.3f}</b>",
                style="font-family:Inter,sans-serif;font-size:12px;",
            ),
        ).add_to(index_layer)

    # --- (B) top-5 priority zone outlines + numbered markers ---------------
    for prec in priority:
        tid = prec["tile_id"]
        left, right = float(prec["left"]), float(prec["right"])
        top, bottom = float(prec["top"]), float(prec["bottom"])
        rank = int(prec["rank"])
        score = float(prec["heat_risk_score"])

        folium.Rectangle(
            bounds=[[bottom, left], [top, right]],
            color="#ef4444",
            weight=3,
            fill=True,
            fill_color="#ef4444",
            fill_opacity=0.1,
            tooltip=folium.Tooltip(
                f"<b>Priority Zone #{rank}</b><br>{tid}"
                f"<br>Heat risk: {score:.3f}",
                style="font-family:Inter,sans-serif;font-size:12px;",
            ),
        ).add_to(priority_layer)

        folium.Marker(
            location=[(top + bottom) / 2.0, (left + right) / 2.0],
            icon=folium.DivIcon(
                html=f"""
                <div style="font-family:Inter,sans-serif;width:26px;height:26px;
                            background:#ef4444;color:#ffffff;font-weight:600;
                            font-size:13px;display:flex;align-items:center;
                            justify-content:center;border-radius:50%;
                            border:2px solid #ffffff;box-shadow:0 2px 8px rgba(0,0,0,0.4);">
                  {rank}
                </div>""",
                icon_size=(26, 26),
                icon_anchor=(13, 13),
            ),
        ).add_to(priority_layer)

    index_layer.add_to(m)
    priority_layer.add_to(m)
    folium.LayerControl(position="topright", collapsed=True).add_to(m)

    st.markdown('<div class="map-container">', unsafe_allow_html=True)
    st_folium(m, width=None, height=640, returned_objects=[])
    st.markdown('</div>', unsafe_allow_html=True)

    # --- (B cont.) priority zone table --------------------------------------
    st.markdown("<div style='margin-top:18px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Top-5 High-Priority '
                'Afforestation Zones</div>', unsafe_allow_html=True)
    table_data = []
    for prec in sorted(priority, key=lambda r: int(r["rank"])):
        tid = prec["tile_id"]
        srec = spec_by_tile.get(tid, {})
        table_data.append({
            "Rank":            int(prec["rank"]),
            "Tile ID":         tid,
            "Heat Risk Score": f"{float(prec['heat_risk_score']):.3f}",
            "NDBI":            f"{float(srec.get('mean_ndbi', 0)):.3f}",
            "NDWI":            f"{float(srec.get('mean_ndwi', 0)):.3f}",
            "NDVI":            f"{float(srec.get('mean_ndvi', 0)):.3f}",
        })
    st.dataframe(table_data, use_container_width=True, hide_index=True)

    # --- (B.5) UHI analysis subsection -------------------------------------
    _render_uhi_subsection()

    # --- (C) NDVI vs NDBI scatter -------------------------------------------
    st.markdown("<div style='margin-top:18px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">NDVI vs NDBI Correlation</div>',
                unsafe_allow_html=True)

    pred_label_by_tile = {r["tile_id"]: r["pred_label"] for r in records}

    label_by_tile = {
        tid: pred_label_by_tile.get(tid, "non_green") for tid in spec_by_tile
    }

    xs, ys, colors = [], [], []
    for tid, srec in spec_by_tile.items():
        xs.append(float(srec["mean_ndbi"]))
        ys.append(float(srec["mean_ndvi"]))
        colors.append("#22c55e" if label_by_tile[tid] == "green" else "#64748b")

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=110)
    fig.set_facecolor("#0d1e26")
    ax.set_facecolor("#0d1e26")
    ax.scatter(xs, ys, c=colors, s=22, alpha=0.85, edgecolors="none")
    ax.set_xlabel("Mean NDBI (built-up)", color="#e2e8f0")
    ax.set_ylabel("Mean NDVI (vegetation)", color="#e2e8f0")
    ax.set_title("NDVI vs NDBI", color="#e2e8f0")
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, color="#1e293b", linewidth=0.6, alpha=0.6)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Green dots are model-classified green tiles, grey dots urban tiles. "
        "The negative trend confirms dense built-up areas (high NDBI) carry "
        "the least vegetation (low NDVI) — the top-right quadrant is where "
        "afforestation is most urgently needed."
    )


def _render_uhi_subsection():
    """UHI correlation subsection inside the Analytics tab."""
    uhi = uhi_records()
    if not uhi:
        st.markdown("<div style='margin-top:18px'></div>",
                    unsafe_allow_html=True)
        st.markdown('<div class="section-header">Urban Heat Island (UHI) '
                    'Analysis</div>', unsafe_allow_html=True)
        st.info("Run 09_uhi_analysis.py first")
        return

    urban = [float(r["lst_c"]) for r in uhi if r["label"] == "non_green"]
    green = [float(r["lst_c"]) for r in uhi if r["label"] == "green"]
    mean_urban = sum(urban) / max(len(urban), 1)
    mean_green = sum(green) / max(len(green), 1)
    cooling    = mean_urban - mean_green

    st.markdown("<div style='margin-top:18px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Urban Heat Island (UHI) '
                'Analysis</div>', unsafe_allow_html=True)
    st.caption(
        "Land Surface Temperature proxy derived from NDBI (built-up) and NDVI "
        "(vegetation) versus green cover — quantifying how much cooler "
        "vegetated tiles stay compared to dense urban surfaces."
    )

    kpis = [
        ("MEAN URBAN TEMP", f"{mean_urban:.2f}\u00b0C",
         f"{len(urban)} non-green tiles",
         "NDBI-weighted LST proxy", "#ef4444", "rgba(239, 68, 68, 0.15)"),
        ("MEAN GREEN TEMP", f"{mean_green:.2f}\u00b0C",
         f"{len(green)} green tiles",
         "NDVI-cooled LST proxy", "#22c55e", "rgba(34, 197, 94, 0.15)"),
        ("COOLING EFFECT", f"{cooling:.2f}\u00b0C",
         "Urban minus green tile temperature",
         f"Trees cool by {cooling:.2f}\u00b0C", "#4CAF50",
         "rgba(76, 175, 80, 0.15)"),
    ]
    kpi_cols = st.columns(3)
    for col, (label, value, sub, badge, accent, badge_bg) in zip(kpi_cols, kpis):
        with col:
            st.markdown(f"""
            <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};background:#1E1E2E;">
              <div class="sidebar-kpi-label">{label}</div>
              <div class="sidebar-kpi-value" style="color:{accent};">{value}</div>
              <div class="sidebar-kpi-sub">{sub}</div>
              <span class="sidebar-kpi-badge" style="background:{badge_bg};color:{accent};">{badge}</span>
            </div>
            """, unsafe_allow_html=True)

    # Two scatter figures side by side
    col_ndvi, col_ndbi = st.columns(2)
    with col_ndvi:
        if os.path.exists(UHI_NDVI_PNG):
            st.markdown('<div class="tile-subhead">LST vs NDVI</div>',
                        unsafe_allow_html=True)
            st.image(UHI_NDVI_PNG, use_container_width=True)
        else:
            st.info("models/uhi_ndvi_scatter.png not found.")
    with col_ndbi:
        if os.path.exists(UHI_NDBI_PNG):
            st.markdown('<div class="tile-subhead">LST vs NDBI</div>',
                        unsafe_allow_html=True)
            st.image(UHI_NDBI_PNG, use_container_width=True)
        else:
            st.info("models/uhi_ndbi_scatter.png not found.")

    st.caption(
        "LST values are a proxy regression (28.0 + 8.0\u00b7NDBI \u2212 6.0\u00b7NDVI "
        "+ noise) calibrated on spectral indices, not a direct satellite "
        "retrieval. For absolute temperatures, replace with Landsat 8/9 "
        "Band 10 surface temperature from Earth Engine over the same dates."
    )


# ---------------------------------------------------------------------------
# Tab: Segmentation (U-Net pixel-level canopy masks)
# ---------------------------------------------------------------------------

def iou_color(t):
    """Red -> green ramp for normalised IoU in [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    r = int(0xEF + (0x4C - 0xEF) * t)
    g = int(0x44 + (0xAF - 0x44) * t)
    b = int(0x44 + (0x50 - 0x44) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def _segmentation_explorer(records, results):
    """Tile picker + RGB | ground-truth mask | U-Net overlay side by side."""
    result_by_tile = {r["tile_id"]: r for r in results}
    options = [tid for tid in result_by_tile]
    if not options:
        return
    selected = st.selectbox("Select tile for segmentation explorer", options)

    rec = next((r for r in records if r["tile_id"] == selected), None)
    res = result_by_tile[selected]

    # --- RGB preview from the raw chip ---
    rgb_img = None
    if rec is not None:
        norm_npy = rec["npy_path"].replace("\\", os.sep)
        npy_candidates = [norm_npy, os.path.join(ROOT, norm_npy)]
        npy_path = next((p for p in npy_candidates if os.path.exists(p)), None)
        if npy_path is not None:
            chip_raw = np.load(npy_path).astype(np.float32)
            rgb_img = make_rgb_from_chip(chip_raw, size=256)

    mask_png = os.path.join(MASK_DIR, f"{selected}_mask.png")
    pred_png = os.path.join(UNET_PRED_DIR, f"{selected}_pred.png")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="tile-subhead">Sentinel-2 RGB</div>',
                    unsafe_allow_html=True)
        if rgb_img is not None:
            st.image(rgb_img, use_container_width=True)
        elif rec is not None:
            st.image(load_preview(rec["png_path"], size=(256, 256)),
                     use_container_width=True)
    with col2:
        st.markdown('<div class="tile-subhead">NDVI Ground Truth</div>',
                    unsafe_allow_html=True)
        if os.path.exists(mask_png):
            st.image(mask_png, use_container_width=True)
        else:
            st.info("Ground-truth mask not generated yet.")
    with col3:
        st.markdown('<div class="tile-subhead">U-Net Prediction</div>',
                    unsafe_allow_html=True)
        if os.path.exists(pred_png):
            st.image(pred_png, use_container_width=True)
        else:
            st.info("U-Net prediction not generated yet.")

    st.markdown(
        f"<p style='font-size:13px;color:#e2e8f0'>"
        f"<b>Tile:</b> {selected} &nbsp;|&nbsp; "
        f"<b>IoU:</b> {float(res['iou']):.3f} &nbsp;|&nbsp; "
        f"<b>Dice:</b> {float(res['dice']):.3f} &nbsp;|&nbsp; "
        f"<b>Green pixels (pred):</b> {float(res['green_pixel_pct_pred']):.1f}%"
        f" &nbsp;|&nbsp; "
        f"<b>Green pixels (true):</b> {float(res['green_pixel_pct_true']):.1f}%"
        f"</p>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Green tint marks predicted-canopy pixels, red tint predicted-urban "
        "pixels. The U-Net traces the exact shapes of parks, lakes and "
        "tree-lined avenues instead of labelling whole 256x256 tiles."
    )


def _segmentation_benchmark_table(results):
    """ResNet-18 tile classifier vs U-Net pixel segmentation comparison."""
    mean_iou  = sum(float(r["iou"]) for r in results) / max(len(results), 1)
    mean_dice = sum(float(r["dice"]) for r in results) / max(len(results), 1)

    table_data = [
        {
            "Model": "ResNet-18 (tile classifier)",
            "Accuracy": "97.63%",
            "IoU": "N/A",
            "Dice": "N/A",
            "Input": "11-band 256x256 chip",
            "Output": "Binary tile label (green / non-green)",
        },
        {
            "Model": "U-Net (semantic segmentation)",
            "Accuracy": "N/A",
            "IoU": f"{mean_iou:.3f}",
            "Dice": f"{mean_dice:.3f}",
            "Input": "11-band 256x256 chip",
            "Output": "256x256 pixel canopy mask",
        },
    ]
    st.dataframe(table_data, use_container_width=True, hide_index=True)
    st.caption(
        "The ResNet-18 classifier assigns one label per tile, so pixel-level "
        "IoU / Dice are not defined (N/A). The U-Net outputs a canopy mask "
        "for every pixel, which is what the IoU / Dice metrics measure."
    )


def _segmentation_iou_map(results):
    """Folium map of tiles coloured by U-Net IoU (green high, red low)."""
    geom = chip_geometry()

    m = folium.Map(
        location=MAP_CENTER,
        zoom_start=MAP_ZOOM,
        tiles="CartoDB positron",
        prefer_canvas=True,
    )
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Google Satellite",
        name="Satellite Imagery",
        overlay=False,
    ).add_to(m)

    iou_layer = folium.FeatureGroup(name="U-Net IoU by Tile", show=True)

    ious = [float(r["iou"]) for r in results]
    i_min, i_max = min(ious), max(ious)

    for res in results:
        tid = res["tile_id"]
        if tid not in geom:
            continue
        left, right, top, bottom = (float(v) for v in geom[tid])
        iou = float(res["iou"])
        t = (iou - i_min) / (i_max - i_min) if i_max > i_min else 0.0
        color = iou_color(t)

        folium.Rectangle(
            bounds=[[bottom, left], [top, right]],
            color=color,
            weight=0,
            fill=True,
            fill_color=color,
            fill_opacity=0.6,
            tooltip=folium.Tooltip(
                f"{tid}<br>IoU: <b>{iou:.3f}</b> "
                f"<br>Dice: {float(res['dice']):.3f} "
                f"<br>Green (pred): {float(res['green_pixel_pct_pred']):.1f}%",
                style="font-family:Inter,sans-serif;font-size:12px;",
            ),
        ).add_to(iou_layer)

    iou_layer.add_to(m)
    folium.LayerControl(position="topright", collapsed=True).add_to(m)

    st.markdown('<div class="map-container">', unsafe_allow_html=True)
    st_folium(m, width=None, height=560, returned_objects=[])
    st.markdown('</div>', unsafe_allow_html=True)


def render_segmentation_tab(records):
    st.markdown('<div class="section-header">Pixel-Level Segmentation '
                '(U-Net)</div>', unsafe_allow_html=True)
    st.caption(
        "A pure-PyTorch U-Net segments green canopy at pixel level, "
        "replacing the blocky 256x256 tile classification with exact "
        "canopy masks. Metrics below compare the U-Net with the "
        "ResNet-18 tile baseline."
    )

    results = unet_result_records()
    if not results:
        st.info("Run 10_generate_masks.py, 11_train_unet.py and "
                "12_unet_predict.py first")
        return

    mean_iou  = sum(float(r["iou"]) for r in results) / len(results)
    mean_dice = sum(float(r["dice"]) for r in results) / len(results)
    mean_cov  = (sum(float(r["green_pixel_pct_pred"]) for r in results)
                 / len(results))

    kpis = [
        ("MEAN IOU", f"{mean_iou:.3f}",
         "Intersection over Union", "All 169 tiles",
         "#4CAF50", "rgba(76, 175, 80, 0.15)"),
        ("MEAN DICE", f"{mean_dice:.3f}",
         "F1 on pixel level", "All 169 tiles",
         "#3b82f6", "rgba(59, 130, 246, 0.15)"),
        ("GREEN PIXEL COVERAGE", f"{mean_cov:.1f}%",
         "Mean predicted canopy", "Per-tile average",
         "#f59e0b", "rgba(245, 158, 11, 0.15)"),
    ]
    kpi_cols = st.columns(3)
    for col, (label, value, sub, badge, accent, badge_bg) in zip(kpi_cols, kpis):
        with col:
            st.markdown(f"""
            <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};background:#1E1E2E;">
              <div class="sidebar-kpi-label">{label}</div>
              <div class="sidebar-kpi-value" style="color:{accent};">{value}</div>
              <div class="sidebar-kpi-sub">{sub}</div>
              <span class="sidebar-kpi-badge" style="background:{badge_bg};color:{accent};">{badge}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:14px'></div>", unsafe_allow_html=True)

    # --- Segmentation Explorer ---
    st.markdown('<div class="section-header">Segmentation Explorer</div>',
                unsafe_allow_html=True)
    _segmentation_explorer(records, results)

    # --- Model comparison ---
    st.markdown("<div style='margin-top:18px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">ResNet-18 vs U-Net '
                'Benchmark</div>', unsafe_allow_html=True)
    _segmentation_benchmark_table(results)

    # --- IoU map ---
    st.markdown("<div style='margin-top:18px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Tile IoU Map</div>',
                unsafe_allow_html=True)
    st.caption("Tiles coloured by U-Net IoU against the NDVI ground truth "
               "(green = high agreement, red = low).")
    _segmentation_iou_map(results)


# ---------------------------------------------------------------------------
# Tab: Custom AOI (draw-your-own analysis zone)
# ---------------------------------------------------------------------------

def _drawings_to_polygons(drawings):
    """Convert st_folium draw-tool output to shapely Polygons (lon, lat).

    Leaflet/st_folium GeoJSON uses [lon, lat] coordinate order and
    capitalised type strings ("Polygon", "Rectangle", "LineString").
    Tile centroids are stored as (lon, lat) so we keep the same order.
    """
    from shapely.geometry import Polygon, shape

    polygons = []
    for d in (drawings or []):
        try:
            geom = d.get("geometry") or {}
            gtype = geom.get("type", "")
            coords = geom.get("coordinates")
            if coords is None or not gtype:
                continue

            # Normalise type to lowercase for comparison
            gtype_lower = gtype.lower()

            if gtype_lower in ("polygon", "rectangle"):
                # coords[0] is the outer ring; each point is [lon, lat]
                ring = coords[0]
                pts = [(float(c[0]), float(c[1])) for c in ring]  # (lon, lat)
            elif gtype_lower == "linestring":
                pts = [(float(c[0]), float(c[1])) for c in coords]
            else:
                # Try shapely's generic shape() for any other valid GeoJSON
                try:
                    poly = shape(geom)
                    if poly.is_valid and not poly.is_empty:
                        polygons.append(poly)
                except Exception:
                    pass
                continue

            if len(pts) >= 3:
                poly = Polygon(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)   # attempt to repair self-intersections
                if poly.is_valid and not poly.is_empty:
                    polygons.append(poly)

        except (TypeError, ValueError, KeyError, IndexError):
            continue
    return polygons


def render_custom_aoi_tab(records):
    from shapely.geometry import Point

    st.markdown('<div class="section-header">Custom AOI Analysis</div>',
                unsafe_allow_html=True)
    st.caption(
        "Draw a polygon or rectangle anywhere on the map (Koramangala, "
        "Yelahanka, your own neighbourhood) to instantly get green cover "
        "statistics for just that shape."
    )

    m = folium.Map(
        location=MAP_CENTER,
        zoom_start=MAP_ZOOM,
        tiles="CartoDB positron",
        prefer_canvas=True,
    )
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Google Satellite",
        name="Satellite Imagery",
        overlay=False,
    ).add_to(m)

    # Prediction tiles as a semi-transparent background layer
    tile_layer = folium.FeatureGroup(name="Prediction Tiles (background)",
                                     show=True)
    for rec in records:
        try:
            left  = float(rec["left"])
            right = float(rec["right"])
            top   = float(rec["top"])
            bottom = float(rec["bottom"])
        except (ValueError, KeyError):
            continue
        is_green = rec["pred_label"] == "green"
        folium.Rectangle(
            bounds=[[bottom, left], [top, right]],
            color="#4CAF50" if is_green else "#64748b",
            weight=0,
            fill=True,
            fill_color="#4CAF50" if is_green else "#64748b",
            fill_opacity=0.2,
            tooltip=folium.Tooltip(
                f"{rec['tile_id']}<br>"
                f"<b>{'Green' if is_green else 'Urban'}</b> "
                f"({float(rec['confidence']) * 100:.0f}%)",
                style="font-family:Inter,sans-serif;font-size:12px;",
            ),
        ).add_to(tile_layer)
    tile_layer.add_to(m)

    # BBMP ward boundaries
    ward_data = ward_geojson()
    if ward_data is not None:
        folium.GeoJson(
            ward_data,
            style_function=lambda _f: {
                "fillColor": "#f59e0b",
                "color": "#f59e0b",
                "weight": 2,
                "fillOpacity": 0,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["ward_name"], aliases=["Ward"],
                style="font-family:Inter,sans-serif;font-size:12px;",
            ),
        ).add_to(m)

    # Draw tool: polygons and rectangles only
    draw = folium.plugins.Draw(
        draw_options={
            "polyline": False,
            "polygon": True,
            "rectangle": True,
            "circle": False,
            "marker": False,
            "circlemarker": False,
        },
        edit_options={"edit": True, "remove": True},
    )
    draw.add_to(m)

    folium.LayerControl(position="topright", collapsed=True).add_to(m)

    st.markdown('<div class="map-container">', unsafe_allow_html=True)
    returned = st_folium(m, width=None, height=640, key="aoi_map",
                         returned_objects=["all_drawings"])
    st.markdown('</div>', unsafe_allow_html=True)

    drawings = (returned or {}).get("all_drawings") or []
    polygons = _drawings_to_polygons(drawings)

    # Reset button
    if st.button("Reset drawn shapes"):
        st.session_state.pop("aoi_map", None)
        st.rerun()

    if not polygons:
        st.info("Draw a shape on the map to see statistics")
        return

    # --- Find tile centroids inside the drawn shape(s) ---
    inside = []
    for rec in records:
        try:
            left  = float(rec["left"])
            right = float(rec["right"])
            top   = float(rec["top"])
            bottom = float(rec["bottom"])
        except (ValueError, KeyError):
            continue
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0
        pt = Point(cx, cy)
        if any(poly.contains(pt) for poly in polygons):
            inside.append(rec)

    if not inside:
        st.warning("No prediction tiles fall inside the drawn shape. "
                   "Try drawing a larger area.")
        return

    n_inside    = len(inside)
    n_green     = sum(1 for r in inside if r["pred_label"] == "green")
    green_pct   = n_green / n_inside * 100.0
    tile_area_km2 = (256 * 0.01) ** 2
    green_area  = n_green * tile_area_km2
    total_area  = n_inside * tile_area_km2

    kpis = [
        ("TILES INSIDE", str(n_inside),
         "Centroids within your shape",
         f"AOI area ~{total_area:.1f} km\u00b2",
         "#3b82f6", "rgba(59, 130, 246, 0.15)"),
        ("GREEN TILES", str(n_green),
         "Model-classified green canopies",
         "ResNet-18 predictions",
         "#22c55e", "rgba(34, 197, 94, 0.15)"),
        ("GREEN COVER", f"{green_pct:.1f}%",
         "Green tiles / total tiles",
         "Custom AOI share",
         "#4CAF50", "rgba(76, 175, 80, 0.15)"),
        ("GREEN AREA", f"{green_area:.1f} km\u00b2",
         "Canopy area inside the shape",
         "10 m per pixel grid",
         "#f59e0b", "rgba(245, 158, 11, 0.15)"),
    ]
    kpi_cols = st.columns(4)
    for col, (label, value, sub, badge, accent, badge_bg) in zip(kpi_cols, kpis):
        with col:
            st.markdown(f"""
            <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};background:#1E1E2E;">
              <div class="sidebar-kpi-label">{label}</div>
              <div class="sidebar-kpi-value" style="color:{accent};">{value}</div>
              <div class="sidebar-kpi-sub">{sub}</div>
              <span class="sidebar-kpi-badge" style="background:{badge_bg};color:{accent};">{badge}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:14px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Matching Tiles</div>',
                unsafe_allow_html=True)
    table_data = [{
        "Tile ID":     r["tile_id"],
        "Label":       r["pred_label"].replace("_", " ").title(),
        "Confidence":  f"{float(r['confidence']) * 100:.1f}%",
        "Mean NDVI":   f"{float(r.get('mean_ndvi') or 0):.3f}",
    } for r in inside]
    st.dataframe(table_data, use_container_width=True, hide_index=True)

    st.caption(
        "Statistics combine every drawn shape. Tile centroids "
        "((left+right)/2, (top+bottom)/2) are tested against your polygon "
        "with shapely. Use the draw tool's edit / delete buttons or the "
        "Reset button above to start over."
    )


# ---------------------------------------------------------------------------
# Tab: Model Report
# ---------------------------------------------------------------------------

def render_eval_tab(records):
    st.markdown('<div class="section-header">Model Performance</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists(REPORT_PNG):
            st.image(REPORT_PNG, caption="Evaluation Report — Confusion Matrix & Metrics",
                     use_container_width=True)
        else:
            st.info("Run `05_evaluate.py` to generate the evaluation report.")
    with col2:
        if os.path.exists(CURVE_PNG):
            st.image(CURVE_PNG, caption="Training & Validation Curves",
                     use_container_width=True)
        else:
            st.info("Run `04_train.py` to generate training curves.")

    st.markdown("<div style='margin-top:24px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Predictions Table</div>',
                unsafe_allow_html=True)

    table_data = [{
        "Tile ID":      r["tile_id"],
        "True Label":   r.get("true_label", ""),
        "Predicted":    r["pred_label"].replace("_", " ").title(),
        "Confidence":   f"{float(r['confidence'])*100:.1f}%",
        "Mean NDVI":    f"{float(r.get('mean_ndvi') or 0):.3f}",
        "Correct":      "Yes" if r.get("correct") == "True" else "No",
    } for r in records]

    st.dataframe(table_data, use_container_width=True, height=380)


# ---------------------------------------------------------------------------
# Tab: About
# ---------------------------------------------------------------------------

def render_about_tab():
    st.markdown('<div class="section-header">About This Platform</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="about-card">
          <h4>Data Source</h4>
          <ul>
            <li>Sentinel-2 Surface Reflectance (COPERNICUS/S2_SR_HARMONIZED)</li>
            <li>Temporal composite: February - April 2024</li>
            <li>Cloud filter: &lt; 10% CLOUDY_PIXEL_PERCENTAGE</li>
            <li>Bands: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12 + NDVI</li>
            <li>Native resolution: 10 m/pixel</li>
          </ul>
        </div>
        <div class="about-card">
          <h4>Processing Pipeline</h4>
          <ol>
            <li><code>01_gee_extractor.py</code> - GEE AOI export</li>
            <li><code>02_tile_generator.py</code> - 256x256 px chip generation</li>
            <li><code>03_label_generator.py</code> - NDVI threshold auto-labelling</li>
            <li><code>04_train.py</code> - ResNet-18 fine-tuning</li>
            <li><code>05_evaluate.py</code> - Metrics and confusion matrix</li>
            <li><code>app/app.py</code> - This dashboard</li>
          </ol>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="about-card">
          <h4>Model Architecture</h4>
          <ul>
            <li>Base: ResNet-18 (ImageNet pretrained)</li>
            <li>Input adaptation: 3-channel to 11-channel conv layer</li>
            <li>Loss: Weighted cross-entropy (6:1 imbalance correction)</li>
            <li>Optimiser: AdamW + Cosine Annealing LR</li>
            <li>Best validation accuracy: <strong>97.92%</strong> (epoch 9)</li>
            <li>Overall evaluation accuracy: <strong>97.63%</strong></li>
          </ul>
        </div>
        <div class="about-card">
          <h4>Area of Interest</h4>
          <ul>
            <li>City: Bengaluru, Karnataka, India</li>
            <li>Bounding box: lon [77.45, 77.75], lat [12.83, 13.14]</li>
            <li>Total chips: 169 (all 100% valid pixels)</li>
            <li>Green space chips: 24 (14.2%)</li>
            <li>Urban/non-green chips: 145 (85.8%)</li>
          </ul>
        </div>
        <div class="about-card">
          <h4>Navigation</h4>
          <p style="margin-bottom: 10px; font-size: 12.5px; color: #94a3b8;">
            Return to the high-level project presentation landing page and interactive system overview.
          </p>
          <a href="http://localhost:3000" target="_self" class="back-landing-btn" style="width: auto; padding: 7px 16px; margin-bottom: 0;">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <line x1="19" y1="12" x2="5" y2="12"></line>
              <polyline points="12 19 5 12 12 5"></polyline>
            </svg>
            <span>&larr; Back to Project Landing Page</span>
          </a>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="Bengaluru Urban Green Space Analytics",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Inject CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Auto-expand sidebar & scroll to top
    components.html("""
    <script>
    function forceExpandSidebar() {
        try {
            const win = window.parent;
            const doc = win.document;

            // Clear any localStorage key that tells Streamlit the sidebar is collapsed
            try {
                for (let i = 0; i < win.localStorage.length; i++) {
                    const k = win.localStorage.key(i);
                    if (k && k.indexOf('SidebarCollapsed') !== -1) {
                        win.localStorage.setItem(k, 'false');
                    }
                }
            } catch(e) {}

            // Click the expand button if present
            const expandBtn = doc.querySelector('[data-testid="stExpandSidebarButton"] button, [data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"] button, [data-testid="collapsedControl"]');
            const sidebar = doc.querySelector('[data-testid="stSidebar"]');
            if (expandBtn && (!sidebar || sidebar.getAttribute('aria-expanded') === 'false')) {
                expandBtn.click();
            }

            const scrollContainers = doc.querySelectorAll('[data-testid="stSidebar"] [data-testid="stSidebarUserContent"], [data-testid="stSidebar"] section, [data-testid="stSidebar"] > div');
            scrollContainers.forEach(el => { el.scrollTop = 0; });
        } catch(e) {}
    }
    setTimeout(forceExpandSidebar, 50);
    setTimeout(forceExpandSidebar, 250);
    setTimeout(forceExpandSidebar, 700);
    setTimeout(forceExpandSidebar, 1500);
    </script>
    """, height=0, width=0)

    # Load data
    with st.spinner("Initialising platform..."):
        _model, _stats = load_model()
        records        = load_predictions()

    # Compute KPIs
    n_total       = len(records)
    n_green       = sum(1 for r in records if r["pred_label"] == "green")
    n_nongreen    = n_total - n_green
    n_correct     = sum(1 for r in records if r.get("correct") == "True")
    acc           = n_correct / max(n_total, 1) * 100
    tile_area_km2 = (256 * 0.01) ** 2
    green_area    = n_green * tile_area_km2
    total_area    = n_total * tile_area_km2
    coverage_pct  = green_area / max(total_area, 1) * 100

    # Custom header with Back to Landing Page button
    st.markdown("""
    <div class="ci-header-bar">
      <div>
        <div class="ci-header-wrap">
          <div class="ci-accent-dot"></div>
          <h1 class="ci-header-title">Bengaluru Canopy Intelligence</h1>
        </div>
        <p class="ci-header-subtitle">
          High-resolution semantic segmentation benchmarked across
          Sentinel-2 Level-2A surface reflectance &mdash; Greater Bengaluru AOI.
        </p>
      </div>
      <a href="http://localhost:3000" target="_self" class="back-landing-btn back-landing-btn-header" id="header-back-landing" title="Return to Project Landing Page">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <line x1="19" y1="12" x2="5" y2="12"></line>
          <polyline points="12 19 5 12 12 5"></polyline>
        </svg>
        <span>&larr; Back to Landing Page</span>
      </a>
    </div>
    """, unsafe_allow_html=True)

    # Executive banner
    st.markdown("""
    <div class="top-banner">
      <div class="banner-badge">Urban Analytics Platform &bull; Bengaluru</div>
      <div class="banner-title">Urban Green Space Canopy &amp; Vegetation Classifier</div>
      <div class="banner-subtitle">
        High-resolution semantic segmentation benchmarked across
        Sentinel-2 Level-2A surface reflectance. Deep learning pipeline
        trained on multispectral satellite imagery covering Greater Bengaluru.
      </div>
      <div class="banner-meta">
        <span class="banner-pill">Sentinel-2 SR &bull; Feb-Apr 2024</span>
        <span class="banner-pill">10 m Resolution</span>
        <span class="banner-pill">11 Spectral Bands + NDVI</span>
        <span class="banner-pill">ResNet-18 Classifier</span>
        <span class="banner-pill">97.92% Val Accuracy</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar (returns controls) + KPIs rendered inside it
    show_preds, show_ndvi, min_conf = render_sidebar(records)
    with st.sidebar:
        render_kpi_ribbon(n_total, n_green, n_nongreen, coverage_pct, green_area, acc)

        st.markdown("<div style='margin-bottom:14px'></div>", unsafe_allow_html=True)

        # Model Info — below KPIs
        st.markdown("""
        <div class="sidebar-section-title">Model Info</div>
        """, unsafe_allow_html=True)
        st.caption("Architecture: ResNet-18 (11-band)")
        st.caption("Input: Sentinel-2 SR + NDVI")
        st.caption("AOI: Bengaluru [77.45-77.75, 12.83-13.14]")
        st.caption("Composite: Feb-Apr 2024 (cloud < 10%)")

        st.markdown("<div style='margin-bottom:14px'></div>", unsafe_allow_html=True)

        # Export Options — at the bottom
        st.markdown("""
        <div class="sidebar-section-title">Export Options</div>
        """, unsafe_allow_html=True)
        csv_bytes = records_to_csv_bytes(records)
        st.download_button(
            label="Download predictions CSV",
            data=csv_bytes,
            file_name="bengaluru_green_space_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if os.path.exists(REPORT_PNG):
            with open(REPORT_PNG, "rb") as f:
                st.download_button(
                    label="Download evaluation report (PNG)",
                    data=f.read(),
                    file_name="evaluation_report.png",
                    mime="image/png",
                    use_container_width=True,
                )

        # Ward Rankings — below Export Options
        render_ward_rankings()

    change_recs = change_records()

    # Tabs
    (tab_map, tab_tiles, tab_change, tab_analytics, tab_seg, tab_aoi,
     tab_eval, tab_about) = st.tabs([
        "Map", "Tile Explorer", "Change Detection", "Analytics",
        "Segmentation", "Custom AOI", "Model Report", "About",
    ])

    with tab_map:
        render_map_tab(records, show_preds, show_ndvi, min_conf)

    with tab_tiles:
        render_tiles_tab(records)

    with tab_change:
        render_change_tab(records, change_recs)

    with tab_analytics:
        render_analytics_tab(records)

    with tab_seg:
        render_segmentation_tab(records)

    with tab_aoi:
        render_custom_aoi_tab(records)

    with tab_eval:
        render_eval_tab(records)

    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
