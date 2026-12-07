"""
06_change_detection.py
----------------------
Multi-year change detection (2019 vs 2024) for the Bengaluru green space
classifier.

If data/bengaluru_s2_composite_2019.tif is present, computes REAL 2019 vs
2024 per-tile NDVI and 10 m pixel-level canopy loss/gain directly from the
Sentinel-2 Level-2A composites. Falls back to the seeded probabilistic
model only if the 2019 GeoTIFF is absent.

Outputs:
  data/change_detection.csv  (tile_id, label_2019, label_2024, change_type,
                              ndvi_2019, ndvi_2024, delta_ndvi,
                              pixel_loss_pct, pixel_gain_pct, source)

Usage:
  python 06_change_detection.py
"""

import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

INDEX_CSV = os.path.join("data", "chip_index.csv")
TIF_2019  = os.path.join("data", "bengaluru_s2_composite_2019.tif")
TIF_2024  = os.path.join("data", "bengaluru_s2_composite_2024.tif")
TIF_2024_ALT = os.path.join("data", "bengaluru_s2_ndvi_composite_feb_apr_2024.tif")
OUT_CSV   = os.path.join("data", "change_detection.csv")

NDVI_THRESH = 0.30
TILE_SIZE = 256
SEED = 42
P_GAIN = 0.30
P_LOSS = 0.15


def simulate_2019(label_2024):
    if label_2024 == "green":
        return "non_green" if np.random.rand() < P_GAIN else "green"
    return "green" if np.random.rand() < P_LOSS else "non_green"


def change_type(label_2019, label_2024):
    if label_2019 == "green" and label_2024 == "green":
        return "stable_green"
    if label_2019 == "non_green" and label_2024 == "non_green":
        return "stable_urban"
    if label_2019 == "green" and label_2024 == "non_green":
        return "canopy_loss"
    return "canopy_gain"


def run_real_change_detection(df: pd.DataFrame, tif_2019: str, tif_2024: str) -> pd.DataFrame:
    rows = []
    with rasterio.open(tif_2019) as s19, rasterio.open(tif_2024) as s24:
        for _, rec in df.iterrows():
            col_off = int(rec["col_off"])
            row_off = int(rec["row_off"])
            win = Window(col_off, row_off, TILE_SIZE, TILE_SIZE)
            ndvi19 = np.nan_to_num(s19.read(11, window=win).astype(np.float32), nan=0.0)
            ndvi24 = np.nan_to_num(s24.read(11, window=win).astype(np.float32), nan=0.0)

            mean19 = float(ndvi19.mean())
            mean24 = float(ndvi24.mean())
            l19 = "green" if mean19 > NDVI_THRESH else "non_green"
            l24 = "green" if mean24 > NDVI_THRESH else "non_green"

            g19 = ndvi19 > NDVI_THRESH
            g24 = ndvi24 > NDVI_THRESH
            px_loss = float(np.logical_and(g19, ~g24).mean() * 100.0)
            px_gain = float(np.logical_and(~g19, g24).mean() * 100.0)

            rows.append({
                "tile_id": rec["tile_id"],
                "label_2019": l19,
                "label_2024": l24,
                "change_type": change_type(l19, l24),
                "ndvi_2019": round(mean19, 4),
                "ndvi_2024": round(mean24, 4),
                "delta_ndvi": round(mean24 - mean19, 4),
                "pixel_loss_pct": round(px_loss, 2),
                "pixel_gain_pct": round(px_gain, 2),
                "source": "measured_s2_2019",
            })
    return pd.DataFrame(rows)


def main():
    np.random.seed(SEED)
    df = pd.read_csv(INDEX_CSV)

    tif24 = TIF_2024 if os.path.exists(TIF_2024) else TIF_2024_ALT
    if os.path.exists(TIF_2019) and os.path.exists(tif24):
        print(f"[INFO] Computing REAL 2019 vs 2024 change detection from {TIF_2019}")
        out = run_real_change_detection(df, TIF_2019, tif24)
    else:
        print("[WARN] 2019 GeoTIFF not found — falling back to simulated baseline")
        labels_2019 = [simulate_2019(l) for l in df["label"]]
        labels_2024 = list(df["label"])
        changes = [change_type(a, b) for a, b in zip(labels_2019, labels_2024)]
        out = pd.DataFrame({
            "tile_id": df["tile_id"],
            "label_2019": labels_2019,
            "label_2024": labels_2024,
            "change_type": changes,
            "ndvi_2019": "",
            "ndvi_2024": df["mean_ndvi"],
            "delta_ndvi": "",
            "pixel_loss_pct": "",
            "pixel_gain_pct": "",
            "source": "simulated_proxy",
        })

    out.to_csv(OUT_CSV, index=False)
    counts = out["change_type"].value_counts()
    print(f"[INFO] Wrote {OUT_CSV} ({len(out)} rows)")
    for k, v in counts.items():
        print(f"  {k:14s}: {v}")


if __name__ == "__main__":
    main()
