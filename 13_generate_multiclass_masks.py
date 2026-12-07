"""
13_generate_multiclass_masks.py
------------------------------
Generates 5-class urban land-cover pixel masks (256x256, uint8 {0..4})
for all Sentinel-2 chips in data/chip_index.csv using physical
multi-spectral indices, and assigns spatial checkerboard folds to prevent
spatial autocorrelation leakage during training/evaluation.

Classes:
  0 : Built-up / Impervious     (#64748b)
  1 : Dense Tree Canopy         (#16a34a)  NDVI > 0.40
  2 : Sparse Veg / Grass        (#86efac)  0.22 < NDVI <= 0.40
  3 : Water / Lakes             (#0284c7)  MNDWI > 0.0 & NDVI < 0.20
  4 : Bare Soil / Open Ground   (#d97706)  BSI > 0.14 & NDBI < 0.14

Outputs:
  data/multiclass_masks/<tile_id>_mc_mask.npy
  data/multiclass_masks/<tile_id>_mc_mask.png
  data/multiclass_index.csv

Usage:
  python 13_generate_multiclass_masks.py
"""

import os
import numpy as np
import pandas as pd
from PIL import Image

CHIP_CSV = os.path.join("data", "chip_index.csv")
OUT_DIR = os.path.join("data", "multiclass_masks")
OUT_CSV = os.path.join("data", "multiclass_index.csv")

CLASS_NAMES = [
    "built_up",
    "dense_canopy",
    "sparse_veg",
    "water",
    "bare_soil",
]

PALETTE = np.array([
    [100, 116, 139],  # 0: Built-up (#64748b)
    [22,  163, 74],   # 1: Dense Canopy (#16a34a)
    [134, 239, 172],  # 2: Sparse Veg (#86efac)
    [2,   132, 199],  # 3: Water (#0284c7)
    [217, 119, 6],    # 4: Bare Soil (#d97706)
], dtype=np.uint8)

EPS = 1e-9
# Band indices: 0:B2 1:B3 2:B4 3:B5 4:B6 5:B7 6:B8 7:B8A 8:B11 9:B12 10:NDVI
B_BLUE, B_GREEN, B_RED, B_NIR, B_SWIR1, B_NDVI = 0, 1, 2, 6, 8, 10


def classify_chip_pixels(chip: np.ndarray) -> np.ndarray:
    """Return uint8 (H, W) mask with values in {0, 1, 2, 3, 4}."""
    c = np.nan_to_num(chip.astype(np.float32), nan=0.0)
    b2, b3, b4 = c[B_BLUE], c[B_GREEN], c[B_RED]
    b8, b11, ndvi = c[B_NIR], c[B_SWIR1], c[B_NDVI]

    mndwi = (b3 - b11) / (b3 + b11 + EPS)
    ndbi = (b11 - b8) / (b11 + b8 + EPS)
    bsi = ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2) + EPS)

    mask = np.zeros(ndvi.shape, dtype=np.uint8)  # 0: Built-up
    water = (mndwi > 0.0) & (ndvi < 0.20)
    dense = (~water) & (ndvi > 0.40)
    sparse = (~water) & (~dense) & (ndvi > 0.22)
    bare = (~water) & (~dense) & (~sparse) & (bsi > 0.14) & (ndbi < 0.14)

    mask[dense] = 1
    mask[sparse] = 2
    mask[water] = 3
    mask[bare] = 4
    return mask


def assign_spatial_fold(row_off: int, col_off: int, tile_size: int = 256, n_folds: int = 5) -> int:
    """Checkerboard 2x2 spatial block fold assignment to reduce spatial leakage."""
    r_blk = int(row_off) // (tile_size * 2)
    c_blk = int(col_off) // (tile_size * 2)
    return (r_blk * 3 + c_blk) % n_folds


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(CHIP_CSV)

    rows = []
    class_totals = np.zeros(len(CLASS_NAMES), dtype=np.int64)

    for _, rec in df.iterrows():
        tid = rec["tile_id"]
        npy_path = str(rec["npy_path"]).replace("\\", os.sep)
        chip = np.load(npy_path)
        mask = classify_chip_pixels(chip)

        mask_npy = os.path.join(OUT_DIR, f"{tid}_mc_mask.npy").replace("\\", "/")
        mask_png = os.path.join(OUT_DIR, f"{tid}_mc_mask.png").replace("\\", "/")
        np.save(mask_npy, mask)
        Image.fromarray(PALETTE[mask], mode="RGB").save(mask_png)

        counts = np.bincount(mask.ravel(), minlength=len(CLASS_NAMES))
        class_totals += counts
        total_px = float(mask.size)
        fold = assign_spatial_fold(rec["row_off"], rec["col_off"])

        row = {
            "tile_id": tid,
            "npy_path": str(rec["npy_path"]).replace("\\", "/"),
            "png_path": str(rec["png_path"]).replace("\\", "/"),
            "mc_mask_path": mask_npy,
            "mc_mask_png": mask_png,
            "spatial_fold": fold,
            "split": "val" if fold == 0 else "train",
            "left": rec["left"],
            "right": rec["right"],
            "top": rec["top"],
            "bottom": rec["bottom"],
        }
        for idx, cname in enumerate(CLASS_NAMES):
            row[f"pct_{cname}"] = round(counts[idx] / total_px * 100.0, 2)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)

    total_all = class_totals.sum()
    n_val = int((out_df["split"] == "val").sum())
    print(f"[INFO] Generated {len(out_df)} 5-class masks -> {OUT_DIR}")
    print(f"[INFO] Spatial split: train={len(out_df) - n_val}, val={n_val} (fold 0)")
    for idx, cname in enumerate(CLASS_NAMES):
        print(f"  Class {idx} ({cname:13s}): {class_totals[idx] / total_all * 100:.2f}%")
    print(f"[INFO] Saved index -> {OUT_CSV}")


if __name__ == "__main__":
    main()
