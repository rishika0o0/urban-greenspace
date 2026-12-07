"""
09_uhi_analysis.py
-------------------
Urban Heat Island (UHI) correlation analysis for the Bengaluru green
space classifier.

If data/bengaluru_landsat_lst_2024.tif is present, extracts REAL Landsat 8/9
Collection 2 Level-2 (ST_B10) Land Surface Temperature (Celsius) per tile
(plus 2019 LST if data/bengaluru_landsat_lst_2019.tif exists). Falls back
to the spectral proxy regression only if the Landsat LST GeoTIFF is absent.

Outputs:
  data/uhi_analysis.csv            (tile_id, mean_ndvi, mean_ndbi, mean_ndwi,
                                    lst_c, lst_2019_c, delta_lst_c, label, source)
  models/uhi_ndvi_scatter.png
  models/uhi_ndbi_scatter.png

Usage:
  python 09_uhi_analysis.py
"""

import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPEC_CSV  = os.path.join("data", "spectral_indices.csv")
CHIP_CSV  = os.path.join("data", "chip_index.csv")
LST_2024  = os.path.join("data", "bengaluru_landsat_lst_2024.tif")
LST_2019  = os.path.join("data", "bengaluru_landsat_lst_2019.tif")
UHI_CSV   = os.path.join("data", "uhi_analysis.csv")
OUT_DIR   = "models"
NDVI_PNG  = os.path.join(OUT_DIR, "uhi_ndvi_scatter.png")
NDBI_PNG  = os.path.join(OUT_DIR, "uhi_ndbi_scatter.png")

SEED      = 42
BASE_TEMP = 28.0
NDBI_COEF = 8.0
NDVI_COEF = 6.0
NOISE_AMP = 0.5

BG_COLOR    = "#0f1f26"
GRID_COLOR  = "#1e293b"
TEXT_COLOR  = "#f1f5f9"
MUTED_COLOR = "#94a3b8"
REG_COLOR   = "#ef4444"
GREEN_PT    = "#34d399"
URBAN_PT    = "#64748b"

os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(SEED)


def build_proxy_lst(df):
    noise = np.random.uniform(-NOISE_AMP, NOISE_AMP, len(df))
    return (
        BASE_TEMP
        + df["mean_ndbi"].to_numpy() * NDBI_COEF
        - df["mean_ndvi"].to_numpy() * NDVI_COEF
        + noise
    )


def sample_landsat_lst(df_chips: pd.DataFrame, tif_path: str) -> list:
    vals = []
    with rasterio.open(tif_path) as src:
        for _, rec in df_chips.iterrows():
            win = from_bounds(
                float(rec["left"]), float(rec["bottom"]),
                float(rec["right"]), float(rec["top"]),
                transform=src.transform,
            )
            arr = src.read(1, window=win, boundless=True, fill_value=np.nan).astype(np.float32)
            vals.append(round(float(np.nanmean(arr)), 3) if np.isfinite(arr).any() else np.nan)
    return vals


def pearson_r(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def make_scatter(df, x_col, xlabel, out_png, title):
    x = df[x_col].to_numpy(dtype=float)
    y = df["lst_c"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    r = pearson_r(x, y)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=110)
    fig.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    colors = [GREEN_PT if lbl == "green" else URBAN_PT for lbl in df["label"]]
    ax.scatter(x, y, c=colors, s=26, alpha=0.88, edgecolors="none", zorder=3)

    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, slope * xs + intercept, color=REG_COLOR, linewidth=2.2, zorder=4)

    ax.set_xlabel(xlabel, color=TEXT_COLOR)
    ax.set_ylabel("Land Surface Temperature (\u00b0C)", color=TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, fontsize=12, pad=10)
    ax.tick_params(colors=MUTED_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.6, alpha=0.7, zorder=0)

    ax.text(
        0.02, 0.97, f"Pearson r = {r:.3f}",
        transform=ax.transAxes, va="top", ha="left",
        color=TEXT_COLOR, fontsize=11,
        bbox=dict(facecolor="#091318", edgecolor=REG_COLOR, boxstyle="round,pad=0.4", alpha=0.9),
    )

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=GREEN_PT, label="Green tiles"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=URBAN_PT, label="Urban tiles"),
        plt.Line2D([], [], color=REG_COLOR, linewidth=2.2, label="Linear fit"),
    ]
    legend = ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=9)
    legend.get_frame().set_facecolor("#091318")
    legend.get_frame().set_edgecolor(GRID_COLOR)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)

    fig.tight_layout()
    fig.savefig(out_png, facecolor=BG_COLOR)
    plt.close(fig)
    return r


def main():
    spec = pd.read_csv(SPEC_CSV)
    chips = pd.read_csv(CHIP_CSV)[["tile_id", "label", "left", "right", "top", "bottom"]]
    uhi = spec.merge(chips, on="tile_id", how="left")

    if os.path.exists(LST_2024):
        print(f"[INFO] Sampling REAL Landsat 8/9 Band 10 LST from {LST_2024}")
        uhi["lst_c"] = sample_landsat_lst(uhi, LST_2024)
        if os.path.exists(LST_2019):
            uhi["lst_2019_c"] = sample_landsat_lst(uhi, LST_2019)
            uhi["delta_lst_c"] = (uhi["lst_c"] - uhi["lst_2019_c"]).round(3)
        else:
            uhi["lst_2019_c"] = ""
            uhi["delta_lst_c"] = ""
        uhi["source"] = "landsat_8_9_st_b10"
    else:
        print("[WARN] Landsat LST GeoTIFF not found — using proxy regression")
        uhi["lst_c"] = build_proxy_lst(uhi).round(3)
        uhi["lst_2019_c"] = ""
        uhi["delta_lst_c"] = ""
        uhi["source"] = "spectral_proxy"

    uhi = uhi[[
        "tile_id", "mean_ndvi", "mean_ndbi", "mean_ndwi",
        "lst_c", "lst_2019_c", "delta_lst_c", "label", "source",
    ]]
    uhi.to_csv(UHI_CSV, index=False)
    print(f"[INFO] Wrote {UHI_CSV} ({len(uhi)} rows, source={uhi['source'].iloc[0]})")

    r_ndvi = make_scatter(uhi, "mean_ndvi", "Mean NDVI (vegetation)", NDVI_PNG, "Landsat LST vs NDVI")
    r_ndbi = make_scatter(uhi, "mean_ndbi", "Mean NDBI (built-up)", NDBI_PNG, "Landsat LST vs NDBI")
    print(f"[INFO] Pearson r (LST vs NDVI) = {r_ndvi:.3f} | (LST vs NDBI) = {r_ndbi:.3f}")


if __name__ == "__main__":
    main()
