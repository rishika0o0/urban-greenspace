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
import folium.plugins
from streamlit_folium import st_folium
from PIL import Image
import altair as alt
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
TIF_PATH      = os.path.join(ROOT, "data", "bengaluru_s2_ndvi_composite_feb_apr_2024.tif")
MC_RESULTS    = os.path.join(ROOT, "data", "unet_mc_results.csv")
MC_PRED_DIR   = os.path.join(ROOT, "data", "unet_mc_predictions")
MC_MASK_DIR   = os.path.join(ROOT, "data", "multiclass_masks")
MC_BEST_MODEL = os.path.join(ROOT, "models", "unet_mc_best.pth")
MC_NORM_STATS = os.path.join(ROOT, "models", "mc_norm_stats.npy")
MC_CONF_PNG   = os.path.join(ROOT, "models", "unet_mc_confusion.png")
MC_CURVE_PNG  = os.path.join(ROOT, "models", "unet_mc_training_curves.png")
MC_LOG_CSV    = os.path.join(ROOT, "models", "unet_mc_train_log.csv")
WARD_EQUITY_CSV     = os.path.join(ROOT, "data", "ward_equity.csv")
WARD_EQUITY_GEOJSON = os.path.join(ROOT, "data", "ward_equity.geojson")
LAKE_CSV      = os.path.join(ROOT, "data", "lake_health.csv")
LAKE_GEOJSON  = os.path.join(ROOT, "data", "lakes.geojson")
ECOLOGY_JSON  = os.path.join(ROOT, "data", "ecology_summary.json")
PATCH_GEOJSON = os.path.join(ROOT, "data", "canopy_patches.geojson")
GAP_GEOJSON   = os.path.join(ROOT, "data", "corridor_gaps.geojson")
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

:root {
    --bg-canvas: #091318;
    --bg-surface: #0f1f26;
    --bg-elevated: #142832;
    --border-subtle: rgba(148, 163, 184, 0.14);
    --accent-emerald: #34d399;
    --text-primary: #f1f5f9;
    --text-muted: #94a3b8;
}

html, body, [class*="css"], [data-testid="stAppViewContainer"], .main, .main .block-container {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg-canvas) !important;
    color: var(--text-muted) !important;
}

#MainMenu        { visibility: hidden !important; display: none !important; }
footer           { visibility: hidden !important; display: none !important; }
[data-testid="stDeployButton"]    { visibility: hidden !important; display: none !important; }
[data-testid="stAppDeployButton"] { visibility: hidden !important; display: none !important; }
.stDeployButton, .stAppDeployButton { visibility: hidden !important; display: none !important; }
[data-testid="stToolbarActions"]  { visibility: hidden !important; display: none !important; }
[data-testid="stDecoration"]      { visibility: hidden !important; display: none !important; }

header[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    padding-top: 0.9rem !important;
    padding-bottom: 2rem !important;
    max-width: 100% !important;
}

/* ---- Unified 64px Command Bar ---- */
.ci-command-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 12px 18px;
    margin-bottom: 14px;
    flex-wrap: wrap;
}
.ci-cmd-left {
    display: flex;
    align-items: center;
    gap: 12px;
}
.ci-accent-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent-emerald);
    border: 1.5px solid #a7f3d0;
    box-shadow: 0 0 10px rgba(52, 211, 153, 0.8), 0 0 20px rgba(52, 211, 153, 0.35);
    flex-shrink: 0;
}
.ci-header-title {
    font-size: 21px;
    font-weight: 650;
    color: var(--text-primary);
    letter-spacing: -0.3px;
    margin: 0;
    line-height: 1.2;
}
.ci-header-subtitle {
    font-size: 12.5px;
    color: var(--text-muted);
    margin: 2px 0 0 0;
    line-height: 1.4;
}
.ci-cmd-pills {
    display: flex;
    gap: 8px;
    align-items: center;
    flex-wrap: wrap;
}
.banner-pill {
    background: rgba(148, 163, 184, 0.08);
    border: 1px solid var(--border-subtle);
    border-radius: 5px;
    padding: 4px 10px;
    font-size: 11px;
    color: #cbd5e1;
    font-weight: 500;
}
.prov-badge-real {
    display: inline-block;
    background: rgba(52, 211, 153, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #34d399;
    font-size: 10.5px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 4px;
    margin-bottom: 8px;
}
.prov-badge-proxy {
    display: inline-block;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.35);
    color: #fbbf24;
    font-size: 10.5px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 4px;
    margin-bottom: 8px;
}

/* ---- Section headers ---- */
.section-header {
    font-size: 11.5px;
    font-weight: 650;
    color: var(--accent-emerald);
    letter-spacing: 1px;
    text-transform: uppercase;
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 6px;
    margin-bottom: 12px;
    margin-top: 8px;
}

/* ---- Map container ---- */
.map-container {
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid var(--border-subtle);
}

/* ---- Sidebar refinement ---- */
[data-testid="stSidebar"] {
    background-color: #060e12 !important;
    border-right: 1px solid var(--border-subtle) !important;
}
.sidebar-section {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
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
    color: #94a3b8 !important;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(52, 211, 153, 0.08);
    border: 1px solid rgba(52, 211, 153, 0.22);
    border-radius: 5px;
    padding: 5px 12px;
    font-size: 11px;
    font-weight: 500;
    color: #e2e8f0;
    margin-bottom: 14px;
}
.status-dot {
    width: 6px; height: 6px;
    background: var(--accent-emerald);
    border-radius: 50%;
    flex-shrink: 0;
}

/* ---- Unified KPI Cards ---- */
.sidebar-kpi-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 12px 14px;
    margin-bottom: 8px;
    box-shadow: none;
    transition: border-color 0.2s ease;
}
.sidebar-kpi-card:hover {
    border-color: rgba(52, 211, 153, 0.35);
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


@st.cache_resource
def load_mc_unet():
    """Load 10-band 5-class U-Net + normalisation stats if available."""
    if not (os.path.exists(MC_BEST_MODEL) and os.path.exists(MC_NORM_STATS)):
        return None, None
    try:
        import importlib.util as _ilu
        mod_path = os.path.join(ROOT, "14_train_multiclass_unet.py")
        spec = _ilu.spec_from_file_location("_mc_unet_mod", mod_path)
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ckpt = torch.load(MC_BEST_MODEL, map_location="cpu", weights_only=False)
        model = mod.MultiClassUNet(
            in_ch=int(ckpt.get("num_bands", 10)),
            num_classes=int(ckpt.get("num_classes", 5)),
            base=int(ckpt.get("base_ch", 24)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        stats = np.load(MC_NORM_STATS, allow_pickle=True).item()
        return model, stats
    except Exception:
        return None, None


@st.cache_data
def mc_unet_records():
    if not os.path.exists(MC_RESULTS):
        return []
    with open(MC_RESULTS, newline="") as f:
        return list(csv.DictReader(f))


@st.cache_data
def lake_records():
    if not os.path.exists(LAKE_CSV):
        return []
    with open(LAKE_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@st.cache_data
def lake_geojson():
    if not os.path.exists(LAKE_GEOJSON):
        return None
    with open(LAKE_GEOJSON, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def ecology_summary():
    if not os.path.exists(ECOLOGY_JSON):
        return None
    with open(ECOLOGY_JSON, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def canopy_patch_geojson():
    if not os.path.exists(PATCH_GEOJSON):
        return None
    with open(PATCH_GEOJSON, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def corridor_gap_geojson():
    if not os.path.exists(GAP_GEOJSON):
        return None
    with open(GAP_GEOJSON, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def ward_equity_records():
    if not os.path.exists(WARD_EQUITY_CSV):
        return []
    with open(WARD_EQUITY_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@st.cache_data
def ward_equity_geojson():
    if not os.path.exists(WARD_EQUITY_GEOJSON):
        return None
    with open(WARD_EQUITY_GEOJSON, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def mc_train_log_records():
    if not os.path.exists(MC_LOG_CSV):
        return []
    with open(MC_LOG_CSV, newline="") as f:
        return list(csv.DictReader(f))


CARTODB_DARK_TILES = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
CARTODB_DARK_ATTR = "&copy; OpenStreetMap contributors &copy; CARTO"
DARK_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
DARK_REF_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
DARK_ATTR = "Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ"
LIGHT_TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
LIGHT_ATTR = "&copy; OpenStreetMap contributors"


def make_dark_map(location=MAP_CENTER, zoom_start=MAP_ZOOM, basemap="darkmatter"):
    """Create a dark-first Folium map (CartoDB DarkMatter or Esri Dark Gray + Satellite/OSM)."""
    if basemap == "esri_dark":
        m = folium.Map(
            location=location,
            zoom_start=zoom_start,
            tiles=DARK_TILES,
            attr=DARK_ATTR,
            prefer_canvas=True,
        )
        folium.TileLayer(
            tiles=DARK_REF_TILES,
            attr=DARK_ATTR,
            name="Dark Place Labels",
            overlay=True,
            show=True,
        ).add_to(m)
        folium.TileLayer(
            tiles=CARTODB_DARK_TILES,
            attr=CARTODB_DARK_ATTR,
            name="CartoDB DarkMatter",
            overlay=False,
        ).add_to(m)
    else:
        m = folium.Map(
            location=location,
            zoom_start=zoom_start,
            tiles=CARTODB_DARK_TILES,
            attr=CARTODB_DARK_ATTR,
            prefer_canvas=True,
        )
        folium.TileLayer(
            tiles=DARK_TILES,
            attr=DARK_ATTR,
            name="Esri Dark Gray",
            overlay=False,
        ).add_to(m)
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Google Satellite",
        name="Satellite Imagery",
        overlay=False,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri",
        name="Esri World Imagery",
        overlay=False,
    ).add_to(m)
    folium.TileLayer(
        tiles=LIGHT_TILES,
        attr=LIGHT_ATTR,
        name="OpenStreetMap",
        overlay=False,
    ).add_to(m)
    return m


def provenance_badge(kind: str, label: str):
    cls = "prov-badge-real" if kind == "real" else "prov-badge-proxy"
    st.markdown(f'<span class="{cls}">{label}</span>', unsafe_allow_html=True)


def style_altair(chart: alt.Chart) -> alt.Chart:
    """Apply unified dark GIS theme to an Altair chart."""
    return (
        chart.configure(background="transparent")
        .configure_axis(
            gridColor="rgba(148, 163, 184, 0.12)",
            domainColor="rgba(148, 163, 184, 0.25)",
            tickColor="rgba(148, 163, 184, 0.25)",
            labelColor="#94a3b8",
            titleColor="#e2e8f0",
        )
        .configure_legend(
            labelColor="#cbd5e1",
            titleColor="#f1f5f9",
            fillColor="#0f1f26",
            strokeColor="rgba(148, 163, 184, 0.14)",
            padding=8,
            cornerRadius=6,
        )
        .configure_title(color="#f1f5f9", fontSize=13, anchor="start")
    )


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
    m = make_dark_map(location=MAP_CENTER, zoom_start=MAP_ZOOM)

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
        eq_by_name = {r["ward_name"]: r for r in ward_equity_records()}
        ward_copy = json.loads(json.dumps(ward_data))
        for feat in ward_copy.get("features", []):
            props = feat.setdefault("properties", {})
            wname = props.get("ward_name", "")
            eq = eq_by_name.get(wname)
            if eq:
                props["pixel_green_pct"] = f"{float(eq['green_cover_pct']):.1f}% (10 m)"
                props["dense_canopy_pct"] = f"{float(eq['dense_canopy_pct']):.1f}%"
            else:
                pct_val = float(props.get("green_cover_pct", 0) or 0)
                props["pixel_green_pct"] = f"{pct_val:.1f}%" if pct_val > 0 else "Sub-tile / N/A"
                props["dense_canopy_pct"] = "N/A"
        ward_layer = folium.FeatureGroup(name="BBMP Ward Boundaries", show=True)
        folium.GeoJson(
            ward_copy,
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
                fields=["ward_name", "pixel_green_pct", "dense_canopy_pct", "total_tiles"],
                aliases=["Ward", "10 m Green Cover", "Dense Canopy", "Sampled Tiles"],
                labels=True,
            ),
            tooltip=folium.GeoJsonTooltip(
                fields=["ward_name", "pixel_green_pct"],
                aliases=["Ward", "Green Cover"],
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
    eq = ward_equity_records()
    if eq:
        st.caption("10 m Sentinel-2 green cover across 24 BBMP zones (18_green_equity.py)")
        ranked = sorted(eq, key=lambda r: float(r["green_cover_pct"]), reverse=True)
        for idx, w in enumerate(ranked, 1):
            pct = float(w["green_cover_pct"])
            dense = float(w["dense_canopy_pct"])
            m2_cap = float(w["dense_m2_per_capita"])
            accent = "#22c55e" if pct >= 35.0 else ("#38bdf8" if pct >= 28.0 else "#f59e0b")
            st.markdown(f"""
            <div class="sidebar-kpi-card" style="border-left:3px solid {accent};
                 padding:7px 10px; margin-bottom:5px;">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <div style="font-size:12px;color:#e2e8f0;font-weight:500;">
                  #{idx} &nbsp;{w['ward_name']}
                </div>
                <div style="font-size:12px;font-weight:600;color:{accent};">
                  {pct:.1f}%
                </div>
              </div>
              <div class="sidebar-kpi-sub" style="margin-top:2px;">
                {dense:.1f}% dense canopy &bull; {m2_cap:.1f} m&sup2;/capita
              </div>
            </div>
            """, unsafe_allow_html=True)
        return

    wards = ward_records()
    if not wards:
        return

    st.caption("BBMP wards ranked by green cover (07_ward_analysis.py)")
    # Exclude zones with 0 majority-green coarse tiles so 0.0% never misleads reviewers
    valid_wards = [
        w for w in sorted(wards, key=lambda r: int(r["rank"]))
        if int(w.get("total_tiles", 0) or 0) > 0 and float(w.get("green_cover_pct", 0) or 0) > 0.0
    ]
    for w in valid_wards:
        pct = float(w["green_cover_pct"])
        accent = "#22c55e" if pct >= 25.0 else "#f59e0b"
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

def render_sidebar(records, show_map_controls=True):
    st.session_state.setdefault("sb_show_preds", True)
    st.session_state.setdefault("sb_show_ndvi", False)
    st.session_state.setdefault("sb_min_conf", 0.0)

    with st.sidebar:
        resnet_model, _ = load_model()
        mc_model, _ = load_mc_unet()
        if resnet_model is not None and mc_model is not None:
            badge_text = "ResNet-18 + 5-Class U-Net Active"
        elif mc_model is not None:
            badge_text = "5-Class U-Net Active"
        elif resnet_model is not None:
            badge_text = "ResNet-18 Active"
        else:
            badge_text = "Offline Cached Mode"

        # Status pill
        st.markdown(f"""
        <div class="status-pill">
          <div class="status-dot"></div>
          {badge_text}
        </div>
        """, unsafe_allow_html=True)

        # Back to landing page button (shown only if LANDING_URL is configured)
        landing_url = os.environ.get("LANDING_URL", "").strip()
        if landing_url:
            st.markdown(f"""
            <a href="{landing_url}" target="_self" class="back-landing-btn" id="sidebar-back-landing" title="Return to Landing Page">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <line x1="19" y1="12" x2="5" y2="12"></line>
                <polyline points="12 19 5 12 12 5"></polyline>
              </svg>
              <span>&larr; Project Landing Page</span>
            </a>
            """, unsafe_allow_html=True)

        if show_map_controls:
            st.markdown("""
            <div class="sidebar-section-title" style="margin-top: 8px;">Map Layer Controls</div>
            """, unsafe_allow_html=True)
            show_preds = st.toggle("Prediction overlay", key="sb_show_preds")
            show_ndvi  = st.toggle("NDVI vegetation heatmap", key="sb_show_ndvi")
            min_conf = st.slider(
                "Minimum confidence",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key="sb_min_conf",
                help="Hide tiles where the model confidence is below this threshold.",
            )
            with st.expander("Tile & NDVI Legend", expanded=False):
                st.markdown("""
                <div class="heatmap-legend" style="margin: 2px 0;">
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
                      <div class="heatmap-legend-desc">Mature trees, dense parks, forest</div>
                    </div>
                  </div>
                  <div class="heatmap-legend-row">
                    <span class="heatmap-swatch" style="background:#669900;"></span>
                    <div>
                      <div class="heatmap-legend-label">Sparse Vegetation</div>
                      <div class="heatmap-legend-desc">Lawns, shrubland, grass patches</div>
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
            st.markdown("<div style='margin-bottom:10px'></div>", unsafe_allow_html=True)
        else:
            show_preds = st.session_state["sb_show_preds"]
            show_ndvi  = st.session_state["sb_show_ndvi"]
            min_conf   = st.session_state["sb_min_conf"]

        # Dataset KPIs Section Title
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


def render_equity_section():
    """24-Zone Green Equity, WHO 9 m2/capita & 3-30-300 Park Walkability Scorecard."""
    import pandas as pd

    eq = ward_equity_records()
    eq_gj = ward_equity_geojson()
    if not eq:
        st.info("Run `18_green_equity.py` to generate 24-zone green equity & 3-30-300 metrics.")
        return

    st.markdown('<div class="section-header">24-Zone Green Equity &amp; 3-30-300 Scorecard</div>',
                unsafe_allow_html=True)
    provenance_badge("real", "Measured 10 m Sentinel-2 Canopy + Synthetic/Census Zone Population")

    df_eq = pd.DataFrame(eq)
    for col in ("green_cover_pct", "dense_canopy_pct", "dense_m2_per_capita", "green_m2_per_capita", "mean_park_dist_m", "within_300m_pct", "equity_3_30_300_score"):
        df_eq[col] = pd.to_numeric(df_eq[col], errors="coerce")

    n_who = int((df_eq["dense_m2_per_capita"] >= 9.0).sum())
    mean_dist = float(df_eq["mean_park_dist_m"].mean())
    mean_300 = float(df_eq["within_300m_pct"].mean())
    best_zone = df_eq.sort_values("equity_3_30_300_score", ascending=False).iloc[0]["ward_name"]

    kpis = [
        ("WHO 9 m\u00b2/CAPITA", f"{n_who} / {len(df_eq)} zones", "Dense canopy >= 9 m\u00b2/resident",
         "WHO urban green standard", "#34d399", "rgba(52, 211, 153, 0.14)"),
        ("AVG PARK DISTANCE", f"{mean_dist:.0f} m", f"{mean_300:.1f}% within 300 m",
         "3-30-300 walkability", "#38bdf8", "rgba(56, 189, 248, 0.14)"),
        ("TOP 3-30-300 ZONE", str(best_zone), f"Lowest: {df_eq.sort_values('equity_3_30_300_score').iloc[0]['ward_name']}",
         "Canopy + proximity score", "#f59e0b", "rgba(245, 158, 11, 0.14)"),
    ]
    for col, (label, val, sub, badge, accent, bg) in zip(st.columns(3), kpis):
        with col:
            st.markdown(f"""
            <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};">
              <div class="sidebar-kpi-label">{label}</div>
              <div class="sidebar-kpi-value" style="color:{accent};">{val}</div>
              <div class="sidebar-kpi-sub">{sub}</div>
              <span class="sidebar-kpi-badge" style="background:{bg};color:{accent};">{badge}</span>
            </div>
            """, unsafe_allow_html=True)

    c_map, c_chart = st.columns([1.15, 1])
    with c_map:
        if eq_gj:
            m_eq = make_dark_map(location=MAP_CENTER, zoom_start=MAP_ZOOM)
            folium.GeoJson(
                eq_gj,
                name="3-30-300 Equity Score",
                style_function=lambda f: {
                    "fillColor": "#34d399" if float(f["properties"].get("equity_3_30_300_score", 0)) >= 80
                    else ("#38bdf8" if float(f["properties"].get("equity_3_30_300_score", 0)) >= 70 else "#ef4444"),
                    "color": "#94a3b8",
                    "weight": 1.2,
                    "fillOpacity": 0.45,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["ward_name", "dense_canopy_pct", "dense_m2_per_capita", "mean_park_dist_m", "equity_3_30_300_score"],
                    aliases=["Zone", "Dense Canopy %", "Dense m²/Capita", "Mean Park Dist (m)", "3-30-300 Score"],
                ),
            ).add_to(m_eq)
            folium.LayerControl(position="topright", collapsed=True).add_to(m_eq)
            st.markdown('<div class="map-container">', unsafe_allow_html=True)
            st_folium(m_eq, width=None, height=430, returned_objects=[])
            st.markdown('</div>', unsafe_allow_html=True)

    with c_chart:
        bar = alt.Chart(df_eq).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("dense_m2_per_capita:Q", title="Dense Canopy (m² per resident)"),
            y=alt.Y("ward_name:N", sort="-x", title=None),
            color=alt.condition(
                alt.datum.dense_m2_per_capita >= 9.0,
                alt.value("#34d399"),
                alt.value("#ef4444"),
            ),
            tooltip=["ward_name", "dense_canopy_pct", "dense_m2_per_capita", "mean_park_dist_m", "equity_3_30_300_score"],
        )
        rule = alt.Chart(pd.DataFrame({"who": [9.0]})).mark_rule(
            color="#f59e0b", strokeDash=[5, 4], strokeWidth=2
        ).encode(x="who:Q")
        st.altair_chart(
            style_altair((bar + rule).properties(height=430, title="Dense Canopy m²/Resident vs WHO 9 m² Target")),
            use_container_width=True,
        )


def render_change_tab(records, change_recs):
    st.markdown('<div class="section-header">Multi-Year Change Detection (2019 vs 2024)</div>',
                unsafe_allow_html=True)
    is_real = bool(change_recs and change_recs[0].get("source") == "measured_s2_2019")
    if is_real:
        provenance_badge("real", "Measured Sentinel-2 SR (Feb-Apr 2019 vs Feb-Apr 2024, 10 m)")
        st.caption(
            "Real 5-year canopy change computed from 2019 and 2024 Sentinel-2 Level-2A "
            "composites across Greater Bengaluru. Red tiles dropped from green to urban."
        )
    else:
        provenance_badge("proxy", "Simulated 2019 Baseline (Run 17_gee_multitemporal_lst.py for real 2019 GEE composite)")
        st.caption(
            "5-year canopy transition across Greater Bengaluru. Red tiles lost "
            "canopy since 2019, green tiles gained vegetation."
        )

    if not change_recs:
        st.info("Run 06_change_detection.py first")
        return

    n_total = len(change_recs)
    counts = {c: sum(1 for r in change_recs if r["change_type"] == c)
              for c in CHANGE_STYLES}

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
    c_view, c_base = st.columns([2, 1])
    with c_view:
        view_mode = st.radio(
            "Map view",
            ["Transition Overlay", "Side-by-Side Synced DualMap (2019 vs 2024)"],
            horizontal=True,
            key="chg_view_mode",
        )
    with c_base:
        use_darkmatter = st.toggle(
            "CartoDB DarkMatter basemap",
            value=True,
            key="chg_darkmatter",
            help="High-contrast dark basemap so green/red canopy change overlays pop.",
        )

    basemap_key = "darkmatter" if use_darkmatter else "esri_dark"
    geom = chip_geometry()
    if view_mode.startswith("Side-by-Side"):
        dm_tiles = CARTODB_DARK_TILES if use_darkmatter else DARK_TILES
        dm_attr = CARTODB_DARK_ATTR if use_darkmatter else DARK_ATTR
        dm = folium.plugins.DualMap(location=MAP_CENTER, zoom_start=MAP_ZOOM, tiles=dm_tiles, attr=dm_attr)
        for rec in change_recs:
            tid = rec["tile_id"]
            if tid not in geom:
                continue
            left, right, top, bottom = (float(v) for v in geom[tid])
            g19 = rec["label_2019"] == "green"
            g24 = rec["label_2024"] == "green"
            folium.Rectangle(
                bounds=[[bottom, left], [top, right]],
                color="#22c55e" if g19 else "#475569", weight=0.5,
                fill=True, fill_color="#22c55e" if g19 else "#475569", fill_opacity=0.45,
                tooltip=f"2019: {rec['label_2019']} ({tid})",
            ).add_to(dm.m1)
            folium.Rectangle(
                bounds=[[bottom, left], [top, right]],
                color="#34d399" if g24 else "#475569", weight=0.5,
                fill=True, fill_color="#34d399" if g24 else "#475569", fill_opacity=0.45,
                tooltip=f"2024: {rec['label_2024']} ({tid})",
            ).add_to(dm.m2)
        st.caption("Left: 2019 canopy state | Right: 2024 canopy state (pan/zoom synced)")
        st.markdown('<div class="map-container">', unsafe_allow_html=True)
        st_folium(dm, width=None, height=560, returned_objects=[])
        st.markdown('</div>', unsafe_allow_html=True)
        return

    m = make_dark_map(location=MAP_CENTER, zoom_start=MAP_ZOOM, basemap=basemap_key)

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

    if is_real:
        st.markdown("<div style='margin-top:16px'></div>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Top-10 Canopy Loss Hotspots (Measured 2019 &rarr; 2024)</div>',
                    unsafe_allow_html=True)
        loss_sorted = sorted(
            change_recs,
            key=lambda r: float(r.get("delta_ndvi") or 0),
        )[:10]
        st.dataframe([
            {
                "Tile ID": r["tile_id"],
                "Change Type": r["change_type"].replace("_", " ").title(),
                "NDVI 2019": float(r["ndvi_2019"]),
                "NDVI 2024": float(r["ndvi_2024"]),
                "Delta NDVI": float(r["delta_ndvi"]),
                "10m Pixel Loss %": float(r["pixel_loss_pct"]),
                "10m Pixel Gain %": float(r["pixel_gain_pct"]),
            }
            for r in loss_sorted
        ], use_container_width=True, hide_index=True)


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
    c_idx, c_dm = st.columns([2, 1])
    with c_idx:
        index_choice = st.radio(
            "Spectral index",
            ["NDVI", "NDBI", "NDWI"],
            horizontal=True,
        )
    with c_dm:
        spec_darkmatter = st.toggle(
            "CartoDB DarkMatter basemap",
            value=True,
            key="spec_darkmatter",
            help="High-contrast dark basemap so green, orange, and blue spectral overlays pop.",
        )

    def spec_values():
        if index_choice == "NDVI":
            vals = [float(r["mean_ndvi"]) for r in spec]
        else:
            key = SPEC_RANGES[index_choice]["key"]
            vals = [float(r[key]) for r in spec]
        return min(vals), max(vals)

    v_min, v_max = spec_values()

    m = make_dark_map(
        location=MAP_CENTER,
        zoom_start=MAP_ZOOM,
        basemap="darkmatter" if spec_darkmatter else "esri_dark",
    )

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

    # --- (B.6) Interactive Afforestation & Cooling Simulator ---------------
    _render_cooling_simulator(spec, priority)

    # --- (C) Interactive Altair NDVI vs NDBI scatter -----------------------
    import pandas as pd
    st.markdown("<div style='margin-top:18px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">NDVI vs NDBI Correlation</div>',
                unsafe_allow_html=True)

    pred_label_by_tile = {r["tile_id"]: r["pred_label"] for r in records}
    scatter_df = pd.DataFrame([
        {
            "tile_id": tid,
            "NDBI": float(srec["mean_ndbi"]),
            "NDVI": float(srec["mean_ndvi"]),
            "Class": "Green Canopy" if pred_label_by_tile.get(tid) == "green" else "Urban / Non-Green",
        }
        for tid, srec in spec_by_tile.items()
    ])
    chart = alt.Chart(scatter_df).mark_circle(size=55, opacity=0.85).encode(
        x=alt.X("NDBI:Q", title="Mean NDBI (built-up density)"),
        y=alt.Y("NDVI:Q", title="Mean NDVI (vegetation)"),
        color=alt.Color(
            "Class:N",
            scale=alt.Scale(domain=["Green Canopy", "Urban / Non-Green"], range=["#34d399", "#64748b"]),
        ),
        tooltip=["tile_id", "Class", alt.Tooltip("NDBI:Q", format=".3f"), alt.Tooltip("NDVI:Q", format=".3f")],
    ).interactive()
    st.altair_chart(style_altair(chart.properties(height=360, title="Interactive NDVI vs NDBI Scatter")), use_container_width=True)

    st.caption(
        "Hover any point to inspect tile ID and spectral indices. The inverse trend confirms "
        "dense built-up surfaces (high NDBI) carry the lowest vegetation (low NDVI)."
    )


def _render_uhi_subsection():
    """UHI correlation subsection inside the Analytics tab with interactive Altair plots."""
    import pandas as pd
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
    is_real_lst = bool(uhi and uhi[0].get("source") == "landsat_8_9_st_b10")
    if is_real_lst:
        provenance_badge("real", "Measured Landsat 8/9 Collection 2 Level-2 (ST_B10, 30 m)")
        lst_badge = "Landsat 8/9 ST_B10"
    else:
        provenance_badge("proxy", "Spectral LST Proxy (Run 17_gee_multitemporal_lst.py for Landsat 8/9 Band 10)")
        lst_badge = "NDBI-weighted LST proxy"

    kpis = [
        ("MEAN URBAN TEMP", f"{mean_urban:.2f}\u00b0C",
         f"{len(urban)} non-green tiles",
         lst_badge, "#ef4444", "rgba(239, 68, 68, 0.15)"),
        ("MEAN GREEN TEMP", f"{mean_green:.2f}\u00b0C",
         f"{len(green)} green tiles",
         lst_badge, "#22c55e", "rgba(34, 197, 94, 0.15)"),
        ("COOLING EFFECT", f"{cooling:.2f}\u00b0C",
         "Urban minus green tile temperature",
         f"Trees cool by {cooling:.2f}\u00b0C", "#4CAF50",
         "rgba(76, 175, 80, 0.15)"),
    ]
    kpi_cols = st.columns(3)
    for col, (label, value, sub, badge, accent, badge_bg) in zip(kpi_cols, kpis):
        with col:
            st.markdown(f"""
            <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};background:var(--bg-surface);">
              <div class="sidebar-kpi-label">{label}</div>
              <div class="sidebar-kpi-value" style="color:{accent};">{value}</div>
              <div class="sidebar-kpi-sub">{sub}</div>
              <span class="sidebar-kpi-badge" style="background:{badge_bg};color:{accent};">{badge}</span>
            </div>
            """, unsafe_allow_html=True)

    df_uhi = pd.DataFrame(uhi)
    for c in ("mean_ndvi", "mean_ndbi", "lst_c"):
        df_uhi[c] = pd.to_numeric(df_uhi[c], errors="coerce")
    df_uhi["Class"] = df_uhi["label"].map({"green": "Green Canopy", "non_green": "Urban / Built-up"})

    col_ndvi, col_ndbi = st.columns(2)
    with col_ndvi:
        pts1 = alt.Chart(df_uhi).mark_circle(size=55, opacity=0.85).encode(
            x=alt.X("mean_ndvi:Q", title="Mean NDVI"),
            y=alt.Y("lst_c:Q", title="LST (°C)", scale=alt.Scale(zero=False)),
            color=alt.Color("Class:N", scale=alt.Scale(domain=["Green Canopy", "Urban / Built-up"], range=["#34d399", "#64748b"])),
            tooltip=["tile_id", "Class", alt.Tooltip("mean_ndvi:Q", format=".3f"), alt.Tooltip("lst_c:Q", format=".2f")],
        )
        reg1 = pts1.transform_regression("mean_ndvi", "lst_c").mark_line(color="#ef4444", strokeWidth=2)
        st.altair_chart(style_altair((pts1 + reg1).properties(height=320, title="LST vs NDVI (Cooling Slope)")), use_container_width=True)
    with col_ndbi:
        pts2 = alt.Chart(df_uhi).mark_circle(size=55, opacity=0.85).encode(
            x=alt.X("mean_ndbi:Q", title="Mean NDBI"),
            y=alt.Y("lst_c:Q", title="LST (°C)", scale=alt.Scale(zero=False)),
            color=alt.Color("Class:N", legend=None, scale=alt.Scale(domain=["Green Canopy", "Urban / Built-up"], range=["#34d399", "#64748b"])),
            tooltip=["tile_id", "Class", alt.Tooltip("mean_ndbi:Q", format=".3f"), alt.Tooltip("lst_c:Q", format=".2f")],
        )
        reg2 = pts2.transform_regression("mean_ndbi", "lst_c").mark_line(color="#f59e0b", strokeWidth=2)
        st.altair_chart(style_altair((pts2 + reg2).properties(height=320, title="LST vs NDBI (Built-Up Heating)")), use_container_width=True)

    st.caption(
        "LST values are a proxy regression (28.0 + 8.0\u00b7NDBI \u2212 6.0\u00b7NDVI "
        "+ noise) calibrated on spectral indices, not a direct satellite "
        "retrieval. For absolute temperatures, replace with Landsat 8/9 "
        "Band 10 surface temperature from Earth Engine over the same dates."
    )


def _render_cooling_simulator(spec, priority):
    """Interactive What-If Afforestation & UHI Cooling Simulator."""
    st.markdown("<div style='margin-top:18px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Afforestation &amp; UHI Cooling Simulator</div>',
                unsafe_allow_html=True)
    st.caption(
        "Simulate planting dense tree canopy across high-heat-risk tiles to "
        "project surface cooling (\u0394\u00b0C), annual carbon sequestration, and tree count."
    )

    if not spec:
        return

    c1, c2 = st.columns(2)
    with c1:
        scope = st.selectbox(
            "Intervention scope",
            ["Top-5 Heat-Risk Priority Zones", "Top-15 Hottest Urban Tiles", "Top-30 Urban Tiles"],
            key="sim_scope",
        )
    with c2:
        add_canopy_pct = st.slider(
            "Target canopy cover addition (% of tile area)",
            min_value=5, max_value=45, value=20, step=5,
            key="sim_canopy_pct",
        )

    spec_sorted = sorted(
        spec,
        key=lambda r: float(r["mean_ndbi"]) - float(r["mean_ndvi"]),
        reverse=True,
    )
    if scope.startswith("Top-5") and priority:
        p_ids = {p["tile_id"] for p in priority}
        target_tiles = [r for r in spec if r["tile_id"] in p_ids] or spec_sorted[:5]
    elif scope.startswith("Top-15"):
        target_tiles = spec_sorted[:15]
    else:
        target_tiles = spec_sorted[:30]

    tile_area_ha = (256 * 0.01) ** 2 * 100.0  # 655.36 ha per 256x256 @ 10m
    n_tiles = len(target_tiles)
    total_area_ha = n_tiles * tile_area_ha
    new_canopy_ha = total_area_ha * (add_canopy_pct / 100.0)

    # Physical proxy: +10% dense canopy shifts mean NDVI by ~+0.045 and reduces NDBI by ~0.030
    delta_ndvi = (add_canopy_pct / 100.0) * 0.45
    delta_ndbi = -(add_canopy_pct / 100.0) * 0.30
    # Using UHI sensitivity: dLST = 8.0*dNDBI - 6.0*dNDVI
    cooling_c = -(8.0 * delta_ndbi - 6.0 * delta_ndvi)
    # Tropical urban tree sequestration ~7.5 tCO2/ha/yr; ~400 trees/ha
    co2_t_yr = new_canopy_ha * 7.5
    est_trees = int(new_canopy_ha * 400)

    kpis = [
        ("PROJECTED COOLING", f"-{cooling_c:.2f}\u00b0C",
         f"Across {n_tiles} target tiles", "UHI sensitivity model",
         "#38bdf8", "rgba(56, 189, 248, 0.15)"),
        ("NEW CANOPY ADDED", f"{new_canopy_ha:,.0f} ha",
         f"+{add_canopy_pct}% across {total_area_ha:,.0f} ha", "10 m spatial grid",
         "#22c55e", "rgba(34, 197, 94, 0.15)"),
        ("CARBON SEQUESTRATION", f"{co2_t_yr:,.0f} tCO\u2082/yr",
         "~7.5 tCO\u2082/ha/yr mature urban canopy", f"~{est_trees:,} urban trees",
         "#f59e0b", "rgba(245, 158, 11, 0.15)"),
    ]
    cols = st.columns(3)
    for col, (label, val, sub, badge, accent, bg) in zip(cols, kpis):
        with col:
            st.markdown(f"""
            <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};background:var(--bg-surface);">
              <div class="sidebar-kpi-label">{label}</div>
              <div class="sidebar-kpi-value" style="color:{accent};">{val}</div>
              <div class="sidebar-kpi-sub">{sub}</div>
              <span class="sidebar-kpi-badge" style="background:{bg};color:{accent};">{badge}</span>
            </div>
            """, unsafe_allow_html=True)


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

    m = make_dark_map(location=MAP_CENTER, zoom_start=MAP_ZOOM)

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


def _render_multiclass_segmentation(records):
    """5-Class Land Cover U-Net (10 raw bands, no NDVI leakage, Spatial CV)."""
    mc_recs = mc_unet_records()
    if not mc_recs:
        st.info("Run `13_generate_multiclass_masks.py`, `14_train_multiclass_unet.py`, and `15_predict_multiclass_unet.py` first.")
        return

    val_recs = [r for r in mc_recs if r.get("split") == "val"] or mc_recs
    val_miou = sum(float(r["macro_iou"]) for r in val_recs) / len(val_recs)
    val_mdice = sum(float(r["macro_dice"]) for r in val_recs) / len(val_recs)
    val_acc = sum(float(r["pixel_acc"]) for r in val_recs) / len(val_recs) * 100.0
    mean_dense = sum(float(r["pred_pct_dense_canopy"]) for r in mc_recs) / len(mc_recs)
    mean_water = sum(float(r["pred_pct_water"]) for r in mc_recs) / len(mc_recs)

    # Colour Legend
    legend_items = [
        ("Built-up / Impervious", "#64748b"),
        ("Dense Tree Canopy", "#16a34a"),
        ("Sparse Veg / Grass", "#86efac"),
        ("Water / Lakes", "#0284c7"),
        ("Bare Soil / Open", "#d97706"),
    ]
    pills = "".join(
        f"<span style='display:inline-flex;align-items:center;gap:6px;margin-right:14px;font-size:12px;color:#e2e8f0;'>"
        f"<span style='width:12px;height:12px;border-radius:3px;background:{c};display:inline-block;'></span>{lbl}</span>"
        for lbl, c in legend_items
    )
    st.markdown(f"<div style='margin:6px 0 14px 0;'>{pills}</div>", unsafe_allow_html=True)

    kpis = [
        ("SPATIAL-VAL MACRO IOU", f"{val_miou:.3f}", "Held-out spatial fold 0", "10 raw bands (no NDVI)", "#4CAF50", "rgba(76, 175, 80, 0.15)"),
        ("SPATIAL-VAL MACRO DICE", f"{val_mdice:.3f}", "5-class balanced F1", f"{len(val_recs)} held-out tiles", "#38bdf8", "rgba(56, 189, 248, 0.15)"),
        ("HELD-OUT PIXEL ACC", f"{val_acc:.1f}%", "Strict spatial block CV", "Zero overlap leakage", "#a78bfa", "rgba(167, 139, 250, 0.15)"),
        ("DENSE CANOPY / WATER", f"{mean_dense:.1f}% / {mean_water:.1f}%", "Mean citywide share", "169 Sentinel-2 chips", "#f59e0b", "rgba(245, 158, 11, 0.15)"),
    ]
    for col, (label, value, sub, badge, accent, badge_bg) in zip(st.columns(4), kpis):
        with col:
            st.markdown(f"""
            <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};background:var(--bg-surface);">
              <div class="sidebar-kpi-label">{label}</div>
              <div class="sidebar-kpi-value" style="color:{accent};">{value}</div>
              <div class="sidebar-kpi-sub">{sub}</div>
              <span class="sidebar-kpi-badge" style="background:{badge_bg};color:{accent};">{badge}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:14px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">5-Class Tile Explorer (10-Band U-Net)</div>', unsafe_allow_html=True)

    mc_by_tile = {r["tile_id"]: r for r in mc_recs}
    # Put spatial-val tiles first so users inspect unseen regions easily
    ordered = sorted(mc_recs, key=lambda r: (0 if r["split"] == "val" else 1, -float(r.get("pred_pct_water") or 0)))
    selected = st.selectbox(
        "Select tile (held-out Spatial-Val tiles listed first)",
        [f"{r['tile_id']} [{r['split'].upper()}]" for r in ordered],
        key="mc_tile_select",
    )
    tid = selected.split(" ")[0]
    mrec = mc_by_tile[tid]
    rec = next((r for r in records if r["tile_id"] == tid), None)

    rgb_img = None
    if rec is not None:
        norm_npy = rec["npy_path"].replace("\\", os.sep)
        npy_path = next((p for p in [norm_npy, os.path.join(ROOT, norm_npy)] if os.path.exists(p)), None)
        if npy_path:
            rgb_img = make_rgb_from_chip(np.load(npy_path).astype(np.float32), size=256)

    ref_png = os.path.join(MC_MASK_DIR, f"{tid}_mc_mask.png")
    pred_png = os.path.join(MC_PRED_DIR, f"{tid}_mc_pred.png")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="tile-subhead">Sentinel-2 RGB</div>', unsafe_allow_html=True)
        if rgb_img is not None:
            st.image(rgb_img, use_container_width=True)
    with c2:
        st.markdown('<div class="tile-subhead">5-Class Spectral Reference</div>', unsafe_allow_html=True)
        if os.path.exists(ref_png):
            st.image(ref_png, use_container_width=True)
    with c3:
        st.markdown('<div class="tile-subhead">10-Band U-Net Prediction</div>', unsafe_allow_html=True)
        if os.path.exists(pred_png):
            st.image(pred_png, use_container_width=True)

    st.markdown(
        f"<p style='font-size:13px;color:#e2e8f0'>"
        f"<b>Split:</b> {mrec['split'].upper()} (Fold {mrec['spatial_fold']}) &nbsp;|&nbsp; "
        f"<b>Pixel Acc:</b> {float(mrec['pixel_acc'])*100:.1f}% &nbsp;|&nbsp; "
        f"<b>Macro IoU:</b> {float(mrec['macro_iou']):.3f} &nbsp;|&nbsp; "
        f"<b>Dense Canopy:</b> {mrec['pred_pct_dense_canopy']}% &nbsp;|&nbsp; "
        f"<b>Sparse Veg:</b> {mrec['pred_pct_sparse_veg']}% &nbsp;|&nbsp; "
        f"<b>Water:</b> {mrec['pred_pct_water']}% &nbsp;|&nbsp; "
        f"<b>Built-up:</b> {mrec['pred_pct_built_up']}%</p>",
        unsafe_allow_html=True,
    )

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        if os.path.exists(MC_CONF_PNG):
            st.image(MC_CONF_PNG, caption="5-Class Spatial-Val Confusion Matrix & Per-Class IoU/Dice", use_container_width=True)
    with col_c2:
        log_recs = mc_train_log_records()
        if log_recs:
            import pandas as pd
            df_log = pd.DataFrame(log_recs)
            for c in ("epoch", "val_macro_iou", "val_macro_dice", "val_pixel_acc"):
                df_log[c] = pd.to_numeric(df_log[c], errors="coerce")
            df_m = df_log.melt("epoch", value_vars=["val_macro_dice", "val_macro_iou", "val_pixel_acc"], var_name="Metric", value_name="Score")
            ch = alt.Chart(df_m).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X("epoch:Q", title="Epoch"),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0.3, 1.0])),
                color=alt.Color("Metric:N", scale=alt.Scale(range=["#34d399", "#38bdf8", "#a78bfa"])),
                tooltip=["epoch", "Metric", alt.Tooltip("Score:Q", format=".3f")],
            )
            st.altair_chart(style_altair(ch.properties(height=340, title="Interactive Spatial-CV Training Progression")), use_container_width=True)
        elif os.path.exists(MC_CURVE_PNG):
            st.image(MC_CURVE_PNG, caption="10-Band 5-Class U-Net Spatial-CV Training Curves", use_container_width=True)

    st.markdown('<div class="section-header">Leakage &amp; Spatial-CV Ablation Comparison</div>', unsafe_allow_html=True)
    ablation = [
        {"Model": "ResNet-18 (tile baseline)", "Bands": "11 (incl. NDVI)", "Split": "Random 80/20", "Classes": "2 (tile-level)", "Key Metric": "97.63% full-set acc"},
        {"Model": "Binary U-Net (Stage 11)", "Bands": "11 (incl. NDVI)", "Split": "Random 80/20", "Classes": "2 (pixel-level)", "Key Metric": "0.944 Val IoU / 0.971 Dice"},
        {"Model": "5-Class U-Net (Stage 14)", "Bands": "10 raw (no NDVI)", "Split": "2x2 Spatial Block CV", "Classes": "5 (Built-up/Dense/Sparse/Water/Bare)", "Key Metric": f"{val_miou:.3f} Val mIoU / {val_mdice:.3f} mDice"},
    ]
    st.dataframe(ablation, use_container_width=True, hide_index=True)


def render_segmentation_tab(records):
    st.markdown('<div class="section-header">Pixel-Level Segmentation '
                '(U-Net)</div>', unsafe_allow_html=True)
    mode = st.radio(
        "Segmentation pipeline",
        ["5-Class Land Cover (10-Band, Spatial CV)", "Binary Canopy (ResNet vs U-Net)"],
        horizontal=True,
        key="seg_mode",
    )
    if mode.startswith("5-Class"):
        st.caption(
            "Pure-PyTorch 5-class U-Net trained ONLY on the 10 raw Sentinel-2 "
            "reflectance bands (excluding precomputed NDVI to prevent target leakage) "
            "and evaluated on held-out spatial checkerboard blocks."
        )
        _render_multiclass_segmentation(records)
        return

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
            <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};background:var(--bg-surface);">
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
# Tab: Lakes & Ecology (Riparian Buffers + NetworkX Corridor Connectivity)
# ---------------------------------------------------------------------------

def render_ecology_tab():
    st.markdown('<div class="section-header">Bengaluru Lake Health &amp; Canopy Connectivity</div>',
                unsafe_allow_html=True)
    st.caption(
        "Sub-tile 10 m ecological analysis extracted from the Sentinel-2 composite: "
        "open-water lakes (MNDWI > 0), algal chlorophyll proxy (NDCI), 100 m / 300 m "
        "riparian green-buffer preservation, and NetworkX canopy corridor connectivity."
    )

    lakes = lake_records()
    eco = ecology_summary()
    if not lakes and not eco:
        st.info("Run `16_lakes_and_connectivity.py` first to generate lake health and connectivity metrics.")
        return

    n_lakes = len(lakes)
    high_risk_lakes = sum(1 for r in lakes if r.get("algal_risk") == "High")
    n_patches = eco.get("total_patches_ge_2ha", 0) if eco else 0
    n_comp = eco.get("connected_components", 0) if eco else 0
    lpi = eco.get("largest_patch_index_pct", 0.0) if eco else 0.0
    n_links = eco.get("corridor_links_500m", 0) if eco else 0

    kpis = [
        ("LAKES DETECTED (>=3 HA)", str(n_lakes), f"{high_risk_lakes} flagged high-NDCI algal risk",
         "MNDWI > 0 & NDVI < 0.2", "#0284c7", "rgba(2, 132, 199, 0.15)"),
        ("CANOPY PATCHES (>=2 HA)", f"{n_patches:,}", f"{eco.get('total_patch_canopy_ha', 0):,.0f} ha mapped",
         f"LPI: {lpi:.2f}% | Mesh: {eco.get('effective_mesh_size_ha', 0):.1f} ha", "#22c55e", "rgba(34, 197, 94, 0.15)"),
        ("ECOLOGICAL CLUSTERS", str(n_comp), f"{n_links:,} corridor links <= 500 m",
         f"Mean link: {eco.get('mean_nearest_link_m', 0):.0f} m", "#a78bfa", "rgba(167, 139, 250, 0.15)"),
    ]
    for col, (label, value, sub, badge, accent, bg) in zip(st.columns(3), kpis):
        with col:
            st.markdown(f"""
            <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};background:var(--bg-surface);">
              <div class="sidebar-kpi-label">{label}</div>
              <div class="sidebar-kpi-value" style="color:{accent};">{value}</div>
              <div class="sidebar-kpi-sub">{sub}</div>
              <span class="sidebar-kpi-badge" style="background:{bg};color:{accent};">{badge}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:14px'></div>", unsafe_allow_html=True)

    # Folium Ecology Map
    m = make_dark_map(location=MAP_CENTER, zoom_start=MAP_ZOOM)

    p_gj = canopy_patch_geojson()
    if p_gj:
        folium.GeoJson(
            p_gj,
            name="Dense Canopy Patches (Top 250)",
            style_function=lambda f: {
                "fillColor": "#16a34a" if (f["properties"].get("bridge_score", 0) < 0.05) else "#f59e0b",
                "color": "#15803d",
                "weight": 1,
                "fillOpacity": 0.45,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["patch_id", "area_ha", "degree", "bridge_score"],
                aliases=["Patch", "Area (ha)", "Corridor Links", "Bridge Centrality"],
            ),
        ).add_to(m)

    l_gj = lake_geojson()
    if l_gj:
        risk_colors = {"High": "#ef4444", "Moderate": "#f59e0b", "Low": "#0284c7"}
        folium.GeoJson(
            l_gj,
            name="Bengaluru Lakes (NDCI & Buffer)",
            style_function=lambda f: {
                "fillColor": risk_colors.get(f["properties"].get("algal_risk"), "#0284c7"),
                "color": "#38bdf8",
                "weight": 1.5,
                "fillOpacity": 0.65,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["lake_name", "area_ha", "algal_risk", "buffer_100m_green_pct", "buffer_300m_green_pct"],
                aliases=["Lake", "Area (ha)", "Algal Risk (NDCI)", "100m Green Buffer %", "300m Green Buffer %"],
            ),
        ).add_to(m)

    g_gj = corridor_gap_geojson()
    if g_gj and g_gj.get("features"):
        folium.GeoJson(
            g_gj,
            name="Priority Canopy Corridor Gaps",
            style_function=lambda _f: {
                "color": "#f43f5e",
                "weight": 3,
                "dashArray": "6 4",
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["from_patch", "to_patch", "gap_distance_m", "combined_cluster_ha"],
                aliases=["From", "To", "Gap (m)", "Combined Cluster (ha)"],
            ),
        ).add_to(m)

    folium.LayerControl(position="topright", collapsed=True).add_to(m)
    st.markdown('<div class="map-container">', unsafe_allow_html=True)
    st_folium(m, width=None, height=580, returned_objects=[])
    st.markdown('</div>', unsafe_allow_html=True)

    c_left, c_right = st.columns([3, 2])
    with c_left:
        st.markdown('<div class="section-header" style="margin-top:16px">Lake Health &amp; Riparian Buffer Scorecard</div>',
                    unsafe_allow_html=True)
        if lakes:
            risk_filter = st.selectbox("Filter by algal risk", ["All", "High", "Moderate", "Low"], key="lake_risk_filter")
            filtered_lakes = lakes if risk_filter == "All" else [r for r in lakes if r["algal_risk"] == risk_filter]
            st.dataframe([
                {
                    "Lake": r["lake_name"],
                    "Area (ha)": float(r["area_ha"]),
                    "Algal Risk": r["algal_risk"],
                    "NDCI": float(r["mean_ndci"]),
                    "100m Green %": float(r["buffer_100m_green_pct"]),
                    "100m Urban %": float(r["buffer_100m_urban_pct"]),
                    "300m Green %": float(r["buffer_300m_green_pct"]),
                }
                for r in filtered_lakes
            ], use_container_width=True, hide_index=True, height=340)

    with c_right:
        st.markdown('<div class="section-header" style="margin-top:16px">Priority Corridor Gaps &amp; Bridge Patches</div>',
                    unsafe_allow_html=True)
        if g_gj and g_gj.get("features"):
            st.dataframe([
                {
                    "From -> To": f"{ft['properties']['from_patch']} -> {ft['properties']['to_patch']}",
                    "Gap (m)": ft["properties"]["gap_distance_m"],
                    "Cluster (ha)": ft["properties"]["combined_cluster_ha"],
                    "Priority": ft["properties"]["corridor_priority"],
                }
                for ft in g_gj["features"]
            ], use_container_width=True, hide_index=True, height=210)
        if eco and eco.get("top_bridge_patches"):
            st.caption("Top keystone bridge patches (NetworkX betweenness centrality):")
            st.dataframe([
                {
                    "Patch": p["patch_id"],
                    "Area (ha)": round(float(p["area_ha"]), 1),
                    "Links": p["degree"],
                    "Centrality": p["bridge_score"],
                }
                for p in eco["top_bridge_patches"]
            ], use_container_width=True, hide_index=True, height=160)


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


def _reset_custom_aoi():
    st.session_state.pop("aoi_map", None)
    st.session_state["aoi_preset"] = "(Draw freely on map)"
    st.session_state["aoi_locality_search"] = ""


def render_custom_aoi_tab(records):
    import sys
    from shapely.geometry import Point, box

    app_dir = os.path.dirname(os.path.abspath(__file__))
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    import aoi_engine

    st.markdown('<div class="section-header">Pixel-Accurate Custom AOI &amp; Live Inference</div>',
                unsafe_allow_html=True)
    st.caption(
        "Draw any polygon/rectangle OR pick a Bengaluru landmark below for exact 10 m "
        "pixel-level green cover, 5-class land cover breakdown, live ResNet-18 Grad-CAM + "
        "U-Net inference, and downloadable vectorised canopy GeoJSON."
    )

    c_loc, c_pre = st.columns([1.2, 1])
    with c_loc:
        loc_query = st.text_input(
            "Search Bengaluru locality (e.g. Indiranagar, Whitefield, HSR Layout, Hebbal)",
            placeholder="Type any Bengaluru neighbourhood...",
            key="aoi_locality_search",
        )
    with c_pre:
        preset_options = ["(Draw freely on map)"] + list(aoi_engine.BENGALURU_LANDMARKS.keys())
        preset = st.selectbox("Or quick-select landmark", preset_options, key="aoi_preset")

    center = MAP_CENTER
    zoom = MAP_ZOOM
    search_hit = aoi_engine.geocode_locality(loc_query) if loc_query else None
    if search_hit is not None:
        hit_name, hit_lon, hit_lat, hit_bbox = search_hit
        center = [hit_lat, hit_lon]
        zoom = 14
        st.caption(f"Centered on **{hit_name}** ({hit_lat:.4f}, {hit_lon:.4f})")
    elif loc_query:
        st.warning(f"Locality '{loc_query}' not matched offline; draw directly on map or pick a landmark.")
    elif preset != "(Draw freely on map)":
        minx, miny, maxx, maxy = aoi_engine.BENGALURU_LANDMARKS[preset]
        center = [(miny + maxy) / 2.0, (minx + maxx) / 2.0]
        zoom = 14

    m = make_dark_map(location=center, zoom_start=zoom)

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
            fill_opacity=0.18,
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
            name="BBMP Ward Boundaries",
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

    if preset != "(Draw freely on map)":
        folium.GeoJson(
            aoi_engine.landmark_geojson(preset),
            name=f"Landmark: {preset}",
            style_function=lambda _f: {
                "fillColor": "#38bdf8",
                "color": "#38bdf8",
                "weight": 3,
                "fillOpacity": 0.15,
            },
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
    returned = st_folium(m, width=None, height=600, key="aoi_map",
                         returned_objects=["all_drawings"])
    st.markdown('</div>', unsafe_allow_html=True)

    drawings = (returned or {}).get("all_drawings") or []
    polygons = _drawings_to_polygons(drawings)
    if not polygons and search_hit is not None:
        polygons = [box(*search_hit[3])]
    elif not polygons and preset != "(Draw freely on map)":
        polygons = [box(*aoi_engine.BENGALURU_LANDMARKS[preset])]

    # Reset / Clear controls
    c_rst, c_hint = st.columns([1, 3])
    with c_rst:
        st.button("Reset / Clear AOI", on_click=_reset_custom_aoi, key="aoi_reset_btn", use_container_width=True)
    with c_hint:
        if not polygons:
            st.caption("Draw a polygon/rectangle on the map, search a locality, or pick a landmark.")

    if not polygons:
        st.info("Draw a shape on the map or pick a Bengaluru landmark above to see 10 m pixel statistics")
        return

    # --- 10 m Pixel-Accurate Clipping + Live Model Inference ---------------
    with st.spinner("Running 10-band U-Net + Grad-CAM..."):
        px_stats = aoi_engine.clip_aoi_pixels(polygons, TIF_PATH)
        live = None
        if px_stats and not px_stats.get("outside_bounds"):
            chip_raw = aoi_engine.extract_centered_chip(
                TIF_PATH, px_stats["centroid_lon"], px_stats["centroid_lat"]
            )
            if chip_raw is not None:
                resnet_model, resnet_stats = load_model()
                mc_model, mc_stats = load_mc_unet()
                live = aoi_engine.run_live_chip_inference(
                    chip_raw, resnet_model, resnet_stats, compute_gradcam,
                    mc_unet_model=mc_model, mc_stats=mc_stats,
                )

    if px_stats and not px_stats.get("outside_bounds"):
        kpis = [
            ("AOI AREA", f"{px_stats['area_ha']:.1f} ha",
             f"{px_stats['pixel_count']:,} Sentinel-2 pixels",
             f"{px_stats['area_km2']:.2f} km\u00b2 exact UTM",
             "#3b82f6", "rgba(59, 130, 246, 0.15)"),
            ("10m GREEN COVER", f"{px_stats['green_pct']:.1f}%",
             f"{px_stats['green_ha']:.1f} ha canopy (NDVI > 0.30)",
             "Sub-tile pixel precision",
             "#22c55e", "rgba(34, 197, 94, 0.15)"),
            ("MEAN NDVI / NDBI", f"{px_stats['mean_ndvi']:.3f} / {px_stats['mean_ndbi']:.3f}",
             f"NDWI: {px_stats['mean_ndwi']:.3f} | MNDWI: {px_stats['mean_mndwi']:.3f}",
             "Multispectral signature",
             "#4CAF50", "rgba(76, 175, 80, 0.15)"),
            ("SURFACE TEMP (LST)" if px_stats.get("lst_source") == "landsat_8_9_st_b10" else "EST. SURFACE TEMP",
             f"{px_stats['lst_est_c']:.1f}\u00b0C",
             f"{px_stats['canopy_polygon_count']} canopy patches vectorised",
             "Landsat 8/9 ST_B10 (30 m)" if px_stats.get("lst_source") == "landsat_8_9_st_b10" else "NDBI/NDVI thermal proxy",
             "#f59e0b", "rgba(245, 158, 11, 0.15)"),
        ]
        for col, (label, value, sub, badge, accent, badge_bg) in zip(st.columns(4), kpis):
            with col:
                st.markdown(f"""
                <div class="sidebar-kpi-card" style="border-left: 3px solid {accent};background:var(--bg-surface);">
                  <div class="sidebar-kpi-label">{label}</div>
                  <div class="sidebar-kpi-value" style="color:{accent};">{value}</div>
                  <div class="sidebar-kpi-sub">{sub}</div>
                  <span class="sidebar-kpi-badge" style="background:{badge_bg};color:{accent};">{badge}</span>
                </div>
                """, unsafe_allow_html=True)

        c_tbl, c_dl = st.columns([3, 1])
        with c_tbl:
            st.markdown('<div class="section-header" style="margin-top:16px">10 m Land-Cover Breakdown Inside AOI</div>',
                        unsafe_allow_html=True)
            st.dataframe(px_stats["class_breakdown"], use_container_width=True, hide_index=True)
        with c_dl:
            st.markdown('<div class="section-header" style="margin-top:16px">Vector Export</div>',
                        unsafe_allow_html=True)
            st.download_button(
                label="Download Canopy GeoJSON",
                data=px_stats["canopy_geojson"],
                file_name="custom_aoi_canopy.geojson",
                mime="application/geo+json",
                use_container_width=True,
            )
            st.caption(f"Exports {px_stats['canopy_polygon_count']} EPSG:4326 canopy polygons.")

        # --- Live Centered 256x256 ResNet + Grad-CAM + 5-Class U-Net Inference ---
        if live is not None:
            st.markdown('<div class="section-header" style="margin-top:16px">Live On-Demand Model Inference (2.56 km Centered Window)</div>',
                        unsafe_allow_html=True)
            cols_live = st.columns(3 if "mc_overlay" in live else 2)
            with cols_live[0]:
                st.markdown('<div class="tile-subhead">Sentinel-2 RGB</div>', unsafe_allow_html=True)
                st.image(live["rgb"], use_container_width=True)
            if "gradcam" in live:
                with cols_live[1]:
                    st.markdown(f'<div class="tile-subhead">ResNet-18 Grad-CAM ({live["resnet_pred"]} {live["resnet_conf"]*100:.0f}%)</div>',
                                unsafe_allow_html=True)
                    jet = jet_colormap()
                    heat = (jet(live["gradcam"])[..., :3] * 255).astype(np.uint8)
                    ov = np.clip(0.5 * live["rgb"].astype(np.float32) + 0.5 * heat.astype(np.float32), 0, 255).astype(np.uint8)
                    st.image(ov, use_container_width=True)
            if "mc_overlay" in live:
                with cols_live[2]:
                    st.markdown('<div class="tile-subhead">5-Class U-Net (10-Band)</div>', unsafe_allow_html=True)
                    st.image(live["mc_overlay"], use_container_width=True)
    else:
        st.warning("Drawn shape falls outside the Sentinel-2 composite bounds.")

    # --- Optional tile-centroid breakdown for multi-tile selections ---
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
        if any(poly.contains(Point(cx, cy)) for poly in polygons):
            inside.append(rec)

    if inside:
        st.markdown('<div class="section-header" style="margin-top:16px">Enclosed Grid Tiles (Centroid Match)</div>',
                    unsafe_allow_html=True)
        table_data = [{
            "Tile ID":     r["tile_id"],
            "Label":       r["pred_label"].replace("_", " ").title(),
            "Confidence":  f"{float(r['confidence']) * 100:.1f}%",
            "Mean NDVI":   f"{float(r.get('mean_ndvi') or 0):.3f}",
        } for r in inside]
        st.dataframe(table_data, use_container_width=True, hide_index=True)

    # --- Custom GeoTIFF / NumPy Chip Upload & Live Inference ---
    st.markdown('<div class="section-header" style="margin-top:20px">Upload Custom Sentinel-2 Chip (.tif / .npy)</div>',
                unsafe_allow_html=True)
    st.caption(
        "Upload any 10-band or 11-band Sentinel-2 GeoTIFF (.tif) or NumPy array (.npy) "
        "to run live ResNet-18 + Grad-CAM + 5-Class U-Net inference on custom imagery."
    )
    uploaded = st.file_uploader("Upload .tif or .npy chip", type=["tif", "tiff", "npy"], key="aoi_upload_chip")
    if uploaded is not None:
        try:
            with st.spinner("Running 10-band U-Net + Grad-CAM..."):
                up_chip = aoi_engine.load_uploaded_chip(uploaded.getvalue(), uploaded.name)
                resnet_model, resnet_stats = load_model()
                mc_model, mc_stats = load_mc_unet()
                up_res = aoi_engine.run_live_chip_inference(
                    up_chip, resnet_model, resnet_stats, compute_gradcam,
                    mc_unet_model=mc_model, mc_stats=mc_stats,
                )
            cols_up = st.columns(3 if "mc_overlay" in up_res else 2)
            with cols_up[0]:
                st.markdown('<div class="tile-subhead">Uploaded RGB</div>', unsafe_allow_html=True)
                st.image(up_res["rgb"], use_container_width=True)
            if "gradcam" in up_res:
                with cols_up[1]:
                    st.markdown(f'<div class="tile-subhead">Grad-CAM ({up_res["resnet_pred"]} {up_res["resnet_conf"]*100:.0f}%)</div>',
                                unsafe_allow_html=True)
                    jet = jet_colormap()
                    heat = (jet(up_res["gradcam"])[..., :3] * 255).astype(np.uint8)
                    ov = np.clip(0.5 * up_res["rgb"].astype(np.float32) + 0.5 * heat.astype(np.float32), 0, 255).astype(np.uint8)
                    st.image(ov, use_container_width=True)
            if "mc_overlay" in up_res:
                with cols_up[2]:
                    st.markdown('<div class="tile-subhead">5-Class U-Net Mask</div>', unsafe_allow_html=True)
                    st.image(up_res["mc_overlay"], use_container_width=True)
                    st.caption("Shares: " + ", ".join(f"{k}: {v}%" for k, v in up_res["mc_shares"].items()))
        except Exception as exc:
            st.error(f"Could not process uploaded chip: {exc}")


# ---------------------------------------------------------------------------
# Tab: Ask Bengaluru Canopy Copilot & Executive Briefs
# ---------------------------------------------------------------------------

def render_copilot_and_briefs_tab(n_total, n_green, coverage_pct, green_area, acc):
    import sys
    app_dir = os.path.dirname(os.path.abspath(__file__))
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    import canopy_copilot
    import brief_generator

    lakes = lake_records()
    equity = ward_equity_records()
    priority = priority_records()
    spec = spectral_records()
    uhi = uhi_records()
    mc_recs = mc_unet_records()
    eco = ecology_summary()

    st.markdown('<div class="section-header">Ask Bengaluru Canopy (Structured Data Copilot)</div>',
                unsafe_allow_html=True)
    st.caption("Query lakes, riparian buffers, 24-zone WHO green equity, heat-risk priority zones, and ecology corridors.")

    st.session_state.setdefault("cp_query_box", canopy_copilot.SAMPLE_PROMPTS[0])
    row1 = st.columns(3)
    for i, (label, full_q) in enumerate(canopy_copilot.QUICK_PROMPT_BUTTONS[:3]):
        if row1[i].button(label, key=f"cp_sample_{i}", use_container_width=True):
            st.session_state["cp_query_box"] = full_q
    row2 = st.columns(2)
    for i, (label, full_q) in enumerate(canopy_copilot.QUICK_PROMPT_BUTTONS[3:]):
        if row2[i].button(label, key=f"cp_sample_{i + 3}", use_container_width=True):
            st.session_state["cp_query_box"] = full_q

    query = st.text_input(
        "Ask a question",
        key="cp_query_box",
    )
    res = canopy_copilot.answer_query(query, lakes, equity, priority, spec, uhi, mc_recs, eco)
    st.markdown(res["answer"])
    if res["table"]:
        st.dataframe(res["table"], use_container_width=True, hide_index=True)
    if res["caption"]:
        st.caption(res["caption"])

    st.markdown("<div style='margin-top:20px'></div>", unsafe_allow_html=True)
    chg_recs = change_records()
    c_br, c_pr = st.columns([1, 1.4])
    with c_br:
        st.markdown('<div class="section-header">One-Click Executive Brief (1-Page PDF / HTML)</div>', unsafe_allow_html=True)
        st.caption("Generates a 1-page printable Bengaluru Canopy Executive Brief with 2019-2024 net canopy change, WHO 9 m²/capita score, top-5 heat-risk zones, and high-risk lakes.")
        brief_html = brief_generator.build_executive_brief_html(
            n_total, n_green, coverage_pct, green_area, acc,
            equity, lakes, priority, eco, change_rows=chg_recs,
        )
        st.download_button(
            label="Export 1-Page Bengaluru Canopy Brief (HTML / Print-to-PDF)",
            data=brief_html.encode("utf-8"),
            file_name="bengaluru_canopy_executive_brief.html",
            mime="text/html",
            type="primary",
            use_container_width=True,
        )

    with c_pr:
        st.markdown('<div class="section-header">Data Provenance &amp; Ground-Truth Audit</div>', unsafe_allow_html=True)
        is_real_chg = bool(chg_recs and chg_recs[0].get("source") == "measured_s2_2019")
        is_real_lst = bool(uhi and uhi[0].get("source") == "landsat_8_9_st_b10")
        prov_rows = [
            {"Layer": "Sentinel-2 11-Band Composite (2024)", "Type": "Measured Satellite", "Resolution": "10 m", "Script": "01_gee_extractor.py"},
            {"Layer": "5-Class U-Net (10 raw bands, Spatial CV)", "Type": "Measured + Leak-Free CV", "Resolution": "10 m", "Script": "13-15_*.py"},
            {"Layer": "56 Lakes, NDCI & 100m/300m Buffers", "Type": "Measured Satellite", "Resolution": "10 m", "Script": "16_lakes_and_connectivity.py"},
            {"Layer": "NetworkX Canopy Patches & Corridor Gaps", "Type": "Measured Satellite", "Resolution": "10 m", "Script": "16_lakes_and_connectivity.py"},
            {"Layer": "24-Zone Green Equity (Canopy + Pop Proxy)", "Type": "Measured Canopy + Est. Pop", "Resolution": "10 m", "Script": "18_green_equity.py"},
            {"Layer": "2019 vs 2024 Change Detection", "Type": "Measured Satellite (S2 2019)" if is_real_chg else "Simulated Proxy", "Resolution": "10 m / 2.56 km", "Script": "06, 17"},
            {"Layer": "Urban Heat Island (LST)", "Type": "Measured Landsat 8/9 ST_B10" if is_real_lst else "Spectral Proxy", "Resolution": "30 m", "Script": "09, 17"},
        ]
        st.dataframe(prov_rows, use_container_width=True, hide_index=True)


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
          <h4>Processing Pipeline (18 Stages)</h4>
          <ol>
            <li><code>01-05</code> - GEE S2 export, tiling, ResNet-18 training &amp; eval</li>
            <li><code>06-09</code> - Change detection, ward overlay, NDBI/NDWI &amp; UHI</li>
            <li><code>10-12</code> - Binary U-Net pixel-level canopy segmentation</li>
            <li><code>13-15</code> - 5-class 10-band U-Net (no NDVI leakage, spatial CV)</li>
            <li><code>16</code> - Lake buffers (NDCI) &amp; NetworkX canopy corridors</li>
            <li><code>17-18</code> - Multi-year GEE/Landsat LST &amp; 24-zone green equity</li>
          </ol>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="about-card">
          <h4>Model Architecture &amp; Benchmarks</h4>
          <ul>
            <li>ResNet-18 (11-band tile baseline): <strong>97.63%</strong> full-set accuracy</li>
            <li>Binary U-Net (11-band, random split): <strong>0.944</strong> Val IoU / <strong>0.971</strong> Dice</li>
            <li>5-Class U-Net (10 raw bands, Spatial CV): <strong>0.684</strong> mIoU / <strong>0.801</strong> mDice</li>
            <li>Spatial-Val Pixel Accuracy: <strong>84.8%</strong> across 36 held-out tiles</li>
          </ul>
        </div>
        <div class="about-card">
          <h4>Area of Interest</h4>
          <ul>
            <li>City: Bengaluru, Karnataka, India</li>
            <li>Bounding box: lon [77.45, 77.75], lat [12.83, 13.14]</li>
            <li>Total chips: 169 (3452 x 3341 px @ 10 m)</li>
            <li>56 Lakes (&ge; 3 ha) &bull; 1,482 Canopy Patches (&ge; 2 ha)</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="Canopy Intelligence — Bengaluru Urban Green Space GIS",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    with st.spinner("Initialising platform..."):
        _model, _stats = load_model()
        records        = load_predictions()

    n_total       = len(records)
    n_green       = sum(1 for r in records if r["pred_label"] == "green")
    n_nongreen    = n_total - n_green
    n_correct     = sum(1 for r in records if r.get("correct") == "True")
    acc           = n_correct / max(n_total, 1) * 100
    tile_area_km2 = (256 * 0.01) ** 2
    green_area    = n_green * tile_area_km2
    total_area    = n_total * tile_area_km2
    coverage_pct  = green_area / max(total_area, 1) * 100

    landing_url = os.environ.get("LANDING_URL", "").strip()
    landing_btn = (
        f'<a href="{landing_url}" target="_self" class="back-landing-btn back-landing-btn-header">&larr; Landing</a>'
        if landing_url else ""
    )
    st.markdown(f"""
    <div class="ci-command-bar">
      <div class="ci-cmd-left">
        <div class="ci-accent-dot"></div>
        <div>
          <h1 class="ci-header-title">Bengaluru Canopy Intelligence</h1>
          <p class="ci-header-subtitle">Sentinel-2 Level-2A (10 m) &bull; ResNet-18 + 5-Class Spatial-CV U-Net &bull; Greater Bengaluru AOI</p>
        </div>
      </div>
      <div class="ci-cmd-pills">
        <span class="banner-pill">169 Chips &bull; 10 m/px</span>
        <span class="banner-pill">5-Class U-Net: 0.641 mIoU</span>
        <span class="banner-pill">56 Lakes &bull; 24 Zones</span>
        {landing_btn}
      </div>
    </div>
    """, unsafe_allow_html=True)

    # 5 Clean Top-Level Workspaces
    workspaces = [
        "Overview & Map",
        "AI Models",
        "Urban Ecology",
        "Custom AOI Lab",
        "Copilot & Briefs",
    ]
    active_ws = st.segmented_control(
        "Workspace",
        workspaces,
        default=workspaces[0],
        label_visibility="collapsed",
        key="main_workspace",
    ) or workspaces[0]

    # Sidebar (map controls shown only on Overview & Map; secondary sections in expanders)
    show_preds, show_ndvi, min_conf = render_sidebar(
        records, show_map_controls=(active_ws == "Overview & Map")
    )
    with st.sidebar:
        render_kpi_ribbon(n_total, n_green, n_nongreen, coverage_pct, green_area, acc)

        with st.expander("Model Info & Export", expanded=False):
            st.caption("ResNet-18 (11-band) + 5-Class U-Net (10-band)")
            st.caption("AOI: Bengaluru [77.45-77.75, 12.83-13.14]")
            st.caption("Composite: Feb-Apr 2024 (cloud < 10%)")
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

        with st.expander("Ward Breakdown (24 BBMP Zones)", expanded=False):
            render_ward_rankings()

    change_recs = change_records()

    if active_ws == "Overview & Map":
        t_map, t_eq, t_chg = st.tabs(["Prediction Map", "24-Zone Green Equity", "Change Detection (DualMap)"])
        with t_map:
            render_map_tab(records, show_preds, show_ndvi, min_conf)
        with t_eq:
            render_equity_section()
        with t_chg:
            render_change_tab(records, change_recs)

    elif active_ws == "AI Models":
        t_seg, t_exp, t_rep = st.tabs(["Segmentation (5-Class & Binary)", "Tile Explorer & Grad-CAM", "Model Report"])
        with t_seg:
            render_segmentation_tab(records)
        with t_exp:
            render_tiles_tab(records)
        with t_rep:
            render_eval_tab(records)

    elif active_ws == "Urban Ecology":
        t_eco, t_uhi = st.tabs(["Lakes & Canopy Connectivity", "Spectral UHI & Cooling Simulator"])
        with t_eco:
            render_ecology_tab()
        with t_uhi:
            render_analytics_tab(records)

    elif active_ws == "Custom AOI Lab":
        render_custom_aoi_tab(records)

    elif active_ws == "Copilot & Briefs":
        t_cp, t_ab = st.tabs(["Copilot & Executive Briefs", "Methodology & About"])
        with t_cp:
            render_copilot_and_briefs_tab(n_total, n_green, coverage_pct, green_area, acc)
        with t_ab:
            render_about_tab()


if __name__ == "__main__":
    main()
