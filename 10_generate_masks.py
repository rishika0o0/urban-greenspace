"""
10_generate_masks.py
--------------------
Pixel-level ground-truth mask generation for U-Net semantic
segmentation training.

For every 256x256 chip in data/chip_index.csv the pre-computed NDVI band
(index 10 of the 11-channel stack) is thresholded at 0.30:

    mask = NDVI > 0.30   ->  uint8 {0, 1}, shape (256, 256)

Masks are written to data/masks/<tile_id>_mask.npy (binary array) and
data/masks/<tile_id>_mask.png (0/255 visualisation). A mask_path column
is added to data/chip_index.csv.

Outputs:
  data/masks/<tile_id>_mask.npy   (169 files)
  data/masks/<tile_id>_mask.png   (169 files)
  data/chip_index.csv             (gains mask_path column)

Usage:
  python 10_generate_masks.py
"""

import os
import numpy as np
import pandas as pd
from PIL import Image

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

CHIP_CSV = os.path.join("data", "chip_index.csv")
MASK_DIR = os.path.join("data", "masks")

B_NDVI   = 10      # NDVI band index in the 11-channel stack
NDVI_THR = 0.30

os.makedirs(MASK_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def load_chip(path):
    """Load a chip .npy as float32 with NaNs zeroed."""
    p = str(path).replace("\\", os.sep)
    if not os.path.exists(p):
        p = os.path.join(".", p)
    chip = np.load(p).astype(np.float32)
    return np.nan_to_num(chip, nan=0.0)


def make_mask(chip):
    """Threshold the NDVI band at 0.30 -> uint8 {0, 1} (H, W)."""
    ndvi = chip[B_NDVI]
    return (ndvi > NDVI_THR).astype(np.uint8)


def main():
    df = pd.read_csv(CHIP_CSV)

    if "mask_path" in df.columns:
        df = df.drop(columns=["mask_path"])

    mask_paths = []
    n_green_px = 0
    n_total_px = 0

    for _, r in df.iterrows():
        tile_id = r["tile_id"]
        chip = load_chip(r["npy_path"])
        mask = make_mask(chip)                       # (256, 256) uint8

        npy_path = os.path.join(MASK_DIR, f"{tile_id}_mask.npy")
        png_path = os.path.join(MASK_DIR, f"{tile_id}_mask.png")
        np.save(npy_path, mask)
        Image.fromarray(mask * 255, mode="L").save(png_path)

        mask_paths.append(npy_path.replace("\\", "/"))
        n_green_px += int(mask.sum())
        n_total_px += mask.size

    df["mask_path"] = mask_paths
    df.to_csv(CHIP_CSV, index=False)

    print(f"Wrote {len(mask_paths)} masks to {MASK_DIR}")
    print(f"Updated {CHIP_CSV} with mask_path column ({len(df)} rows)")
    print(f"Ground-truth green pixel coverage: "
          f"{n_green_px / n_total_px * 100:.2f}%")


if __name__ == "__main__":
    main()
