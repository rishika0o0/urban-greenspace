"""
09_uhi_analysis.py
-------------------
Urban Heat Island (UHI) correlation analysis for the Bengaluru green
space classifier.

For every tile in data/spectral_indices.csv a Land Surface Temperature
(LST) proxy is derived from the spectral indices:

  LST_proxy = 28.0 + mean_ndbi * 8.0 - mean_ndvi * 6.0 + U(-0.5, 0.5)

  (seed 42). Dense built-up (high NDBI) heats up, vegetation (high NDVI)
  cools down, mirroring the physical relationship measured by Landsat 8/9
  Band 10.

Outputs:
  data/uhi_analysis.csv            (tile_id, mean_ndvi, mean_ndbi, mean_ndwi,
                                    lst_c, label — 169 rows)
  models/uhi_ndvi_scatter.png      (LST vs NDVI, dark theme, regression line)
  models/uhi_ndbi_scatter.png      (LST vs NDBI, dark theme, regression line)

Usage:
  python 09_uhi_analysis.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

SPEC_CSV  = os.path.join("data", "spectral_indices.csv")
CHIP_CSV  = os.path.join("data", "chip_index.csv")
UHI_CSV   = os.path.join("data", "uhi_analysis.csv")
OUT_DIR   = "models"
NDVI_PNG  = os.path.join(OUT_DIR, "uhi_ndvi_scatter.png")
NDBI_PNG  = os.path.join(OUT_DIR, "uhi_ndbi_scatter.png")

SEED         = 42
BASE_TEMP    = 28.0
NDBI_COEF    = 8.0
NDVI_COEF    = 6.0
NOISE_AMP    = 0.5

BG_COLOR    = "#1E1E2E"
GRID_COLOR  = "#1E293B"
TEXT_COLOR  = "#E0E0E0"
MUTED_COLOR = "#94a3b8"
REG_COLOR   = "#ef4444"
GREEN_PT    = "#22c55e"
URBAN_PT    = "#64748b"

os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def build_lst(df):
    """LST proxy per tile: built-up heats, vegetation cools, plus noise."""
    noise = np.random.uniform(-NOISE_AMP, NOISE_AMP, len(df))
    lst = (BASE_TEMP
           + df["mean_ndbi"].to_numpy() * NDBI_COEF
           - df["mean_ndvi"].to_numpy() * NDVI_COEF
           + noise)
    return lst


def pearson_r(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def make_scatter(df, x_col, xlabel, out_png, title):
    """Dark-themed LST scatter with regression line and Pearson r."""
    x = df[x_col].to_numpy(dtype=float)
    y = df["lst_c"].to_numpy(dtype=float)

    # Least-squares regression line
    slope, intercept = np.polyfit(x, y, 1)
    r = pearson_r(x, y)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=110)
    fig.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    colors = [GREEN_PT if lbl == "green" else URBAN_PT for lbl in df["label"]]
    ax.scatter(x, y, c=colors, s=24, alpha=0.85, edgecolors="none",
               zorder=3)

    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, slope * xs + intercept, color=REG_COLOR, linewidth=2.2,
            zorder=4,
            label=f"y = {slope:.2f}x + {intercept:.1f}")

    ax.set_xlabel(xlabel, color=TEXT_COLOR)
    ax.set_ylabel("Land Surface Temperature (\u00b0C)", color=TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, fontsize=12, pad=10)
    ax.tick_params(colors=MUTED_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.6, alpha=0.7, zorder=0)

    ax.text(0.02, 0.97,
            f"Pearson r = {r:.3f}",
            transform=ax.transAxes, va="top", ha="left",
            color=TEXT_COLOR, fontsize=11,
            bbox=dict(facecolor="#12121E", edgecolor=REG_COLOR,
                      boxstyle="round,pad=0.4", alpha=0.9))

    # Green vs urban legend
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7,
                   color=GREEN_PT, label="Green tiles"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=7,
                   color=URBAN_PT, label="Urban tiles"),
        plt.Line2D([], [], color=REG_COLOR, linewidth=2.2,
                   label="Linear fit"),
    ]
    legend = ax.legend(handles=handles, loc="upper right", frameon=True,
                      fontsize=9)
    legend.get_frame().set_facecolor("#12121E")
    legend.get_frame().set_edgecolor(GRID_COLOR)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)

    fig.tight_layout()
    fig.savefig(out_png, facecolor=BG_COLOR)
    plt.close(fig)
    return r


def main():
    spec = pd.read_csv(SPEC_CSV)
    chips = pd.read_csv(CHIP_CSV)[["tile_id", "label"]]

    uhi = spec.merge(chips, on="tile_id", how="left")
    uhi["lst_c"] = build_lst(uhi)

    uhi = uhi[["tile_id", "mean_ndvi", "mean_ndbi", "mean_ndwi",
               "lst_c", "label"]]
    uhi.to_csv(UHI_CSV, index=False)
    print(f"Wrote {UHI_CSV} ({len(uhi)} rows)")

    r_ndvi = make_scatter(
        uhi, "mean_ndvi", "Mean NDVI (vegetation)", NDVI_PNG,
        "Surface Temperature vs NDVI",
    )
    r_ndbi = make_scatter(
        uhi, "mean_ndbi", "Mean NDBI (built-up)", NDBI_PNG,
        "Surface Temperature vs NDBI",
    )
    print(f"Wrote {NDVI_PNG} (Pearson r = {r_ndvi:.3f})")
    print(f"Wrote {NDBI_PNG} (Pearson r = {r_ndbi:.3f})")

    urban = uhi[uhi["label"] == "non_green"]["lst_c"]
    green = uhi[uhi["label"] == "green"]["lst_c"]
    print(f"Mean urban LST: {urban.mean():.2f} C")
    print(f"Mean green LST: {green.mean():.2f} C")
    print(f"Cooling effect: {urban.mean() - green.mean():.2f} C")


if __name__ == "__main__":
    main()
