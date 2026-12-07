"""
08_spectral_indices.py
----------------------
Multi-index spectral fusion (NDBI & NDWI) and afforestation priority
zoning for the Bengaluru green space classifier.

For every 256x256 chip in data/chip_index.csv the 11-band Sentinel-2
stack is loaded and three per-tile mean indices are computed:

  NDVI  (B8  - B4)  / (B8  + B4)   -> band 10 (pre-computed band)
  NDBI  (B11 - B8)  / (B11 + B8)   -> bands 8 / 6  (built-up density)
  NDWI  (B3  - B8)  / (B3  + B8)   -> bands 1 / 6  (open water)

A composite heat_risk_score is derived from min-max normalised NDBI and
(1 - NDVI):

  heat_risk_score = (ndbi_norm + (1 - ndvi_norm)) / 2

The top 5 tiles by heat_risk_score are written as high-priority
afforestation zones.

Outputs:
  data/spectral_indices.csv  (tile_id, mean_ndvi, mean_ndbi, mean_ndwi)
  data/priority_zones.csv    (tile_id, heat_risk_score, rank, left, right, top, bottom)

Usage:
  python 08_spectral_indices.py
"""

import os
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

INDEX_CSV = os.path.join("data", "chip_index.csv")
SPEC_CSV  = os.path.join("data", "spectral_indices.csv")
PRIORITY_CSV = os.path.join("data", "priority_zones.csv")

EPS = 1e-9
TOP_N = 5

# Band indices inside the 11-channel chip stack
# 0:B2 1:B3 2:B4 3:B5 4:B6 5:B7 6:B8 7:B8A 8:B11 9:B12 10:NDVI
B_SWIR1 = 8    # B11
B_GREEN = 1    # B3
B_NIR   = 6    # B8
B_NDVI  = 10


# ---------------------------------------------------------------------------
# Index computation
# ---------------------------------------------------------------------------

def compute_indices(chip):
    """Return (mean_ndvi, mean_ndbi, mean_ndwi) for an (11, H, W) chip array."""
    swir = chip[B_SWIR1]
    nir  = chip[B_NIR]
    grn  = chip[B_GREEN]

    ndbi = (swir - nir) / (swir + nir + EPS)
    ndwi = (grn - nir)  / (grn + nir + EPS)
    ndvi = chip[B_NDVI]

    return float(np.nanmean(ndvi)), float(np.nanmean(ndbi)), float(np.nanmean(ndwi))


def min_max(series):
    lo, hi = series.min(), series.max()
    if hi - lo < EPS:
        return series * 0.0
    return (series - lo) / (hi - lo)


def main():
    df = pd.read_csv(INDEX_CSV)

    rows = []
    for _, r in df.iterrows():
        npy_path = str(r["npy_path"]).replace("\\", os.sep)
        candidates = [npy_path, os.path.join(".", npy_path)]
        path = next((p for p in candidates if os.path.exists(p)), None)
        if path is None:
            print(f"  !! chip not found for {r['tile_id']}: {npy_path}")
            continue
        chip = np.nan_to_num(np.load(path).astype(np.float32), nan=0.0)
        ndvi, ndbi, ndwi = compute_indices(chip)
        rows.append({
            "tile_id":   r["tile_id"],
            "mean_ndvi": ndvi,
            "mean_ndbi": ndbi,
            "mean_ndwi": ndwi,
        })

    spec = pd.DataFrame(rows)
    spec.to_csv(SPEC_CSV, index=False)
    print(f"Wrote {SPEC_CSV} ({len(spec)} rows)")

    # --- Heat risk score & priority zones -------------------------------
    ndbi_norm = min_max(spec["mean_ndbi"])
    ndvi_norm = min_max(spec["mean_ndvi"])
    spec["ndbi_norm"] = ndbi_norm
    spec["ndvi_norm"] = ndvi_norm
    spec["heat_risk_score"] = (ndbi_norm + (1.0 - ndvi_norm)) / 2.0

    merged = spec.merge(
        df[["tile_id", "left", "right", "top", "bottom"]], on="tile_id"
    ).sort_values("heat_risk_score", ascending=False).head(TOP_N)

    priority = merged[[
        "tile_id", "heat_risk_score"
    ]].copy()
    priority.insert(1, "rank", range(1, len(priority) + 1))
    priority = priority.merge(
        merged[["tile_id", "left", "right", "top", "bottom"]], on="tile_id"
    )
    priority = priority.sort_values("rank")
    priority.to_csv(PRIORITY_CSV, index=False)
    print(f"Wrote {PRIORITY_CSV} ({len(priority)} rows)")

    print("\nTop-5 high-priority afforestation zones:")
    table = priority.merge(
        spec[["tile_id", "mean_ndbi", "mean_ndwi", "mean_ndvi"]], on="tile_id"
    )
    print(table[[
        "rank", "tile_id", "heat_risk_score",
        "mean_ndbi", "mean_ndwi", "mean_ndvi",
    ]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
