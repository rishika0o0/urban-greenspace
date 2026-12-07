"""
12_unet_predict.py
-------------------
Runs the trained U-Net over every chip and produces pixel-level
green-canopy segmentation overlays plus per-tile IoU / Dice metrics.

Outputs:
  data/unet_predictions/<tile_id>_pred.png  (RGB with green/red overlay)
  data/unet_predictions/<tile_id>_mask.npy   (uint8 0/1 predicted mask)
  data/unet_results.csv (tile_id, iou, dice,
                        green_pixel_pct_pred, green_pixel_pct_true)

Overlay convention: predicted-green pixels tinted #4CAF50 at 50% alpha,
predicted non-green pixels tinted #ef4444 at 50% alpha, over the
true-colour (B4/B3/B2) preview.

Usage:
  python 12_unet_predict.py
"""

import os
import numpy as np
import pandas as pd
import torch
from PIL import Image

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("_unet_mod", "11_train_unet.py")
_unet_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_unet_mod)
UNet = _unet_mod.UNet

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

CHIP_CSV   = os.path.join("data", "chip_index.csv")
NORM_STATS = os.path.join("models", "norm_stats.npy")
BEST_MODEL = os.path.join("models", "unet_best.pth")
PRED_DIR   = os.path.join("data", "unet_predictions")
RESULTS_CSV = os.path.join("data", "unet_results.csv")

NUM_BANDS = 11
THRESH    = 0.5

GREEN_TINT = np.array([0x4C, 0xAF, 0x50], dtype=np.float32)   # #4CAF50
RED_TINT   = np.array([0xEF, 0x44, 0x44], dtype=np.float32)    # #ef4444
ALPHA      = 0.5

os.makedirs(PRED_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_chip(path):
    p = str(path).replace("\\", os.sep)
    if not os.path.exists(p):
        p = os.path.join(".", p)
    return np.nan_to_num(np.load(p).astype(np.float32), nan=0.0)


def percentile_stretch(arr, lo=2, hi=98):
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    p_lo, p_hi = np.percentile(valid, [lo, hi])
    if p_hi == p_lo:
        return np.zeros_like(arr, dtype=np.uint8)
    stretched = np.clip((arr - p_lo) / (p_hi - p_lo) * 255.0, 0, 255)
    return np.nan_to_num(stretched, nan=0.0).astype(np.uint8)


def make_rgb(chip_raw, size=256):
    """True-colour preview (bands 2,1,0 = B4,B3,B2) with percentile stretch."""
    r = percentile_stretch(chip_raw[2])
    g = percentile_stretch(chip_raw[1])
    b = percentile_stretch(chip_raw[0])
    rgb = np.stack([r, g, b], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32)


def tile_metrics(pred, true):
    """Per-tile IoU and Dice for binary masks (uint8 0/1)."""
    pred = pred.astype(bool)
    true = true.astype(bool)
    inter = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()
    iou = inter / (union + 1e-8)
    dice = 2 * inter / (pred.sum() + true.sum() + 1e-8)
    return float(iou), float(dice)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(BEST_MODEL, map_location=device)
    model = UNet()
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"[INFO] Loaded {BEST_MODEL} "
          f"(epoch {ckpt.get('epoch', '?')}, "
          f"val_dice {ckpt.get('val_dice', 0):.4f})")

    stats = np.load(NORM_STATS, allow_pickle=True).item()
    mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
    std  = np.asarray(stats["std"],  dtype=np.float32)[:, None, None]

    df = pd.read_csv(CHIP_CSV)

    rows = []
    with torch.no_grad():
        for _, r in df.iterrows():
            tile_id = r["tile_id"]
            chip_raw = load_chip(r["npy_path"])
            chip_norm = (chip_raw - mean) / std

            x = torch.tensor(chip_norm[None], dtype=torch.float32).to(device)
            prob = model(x)[0, 0].cpu().numpy()          # (256, 256)
            pred = (prob > THRESH).astype(np.uint8)

            # Ground-truth NDVI mask
            mpath = str(r["mask_path"]).replace("\\", os.sep)
            if not os.path.exists(mpath):
                mpath = os.path.join(".", mpath)
            true = np.load(mpath).astype(np.uint8)

            np.save(os.path.join(PRED_DIR, f"{tile_id}_mask.npy"), pred)

            # Overlay PNG
            rgb = make_rgb(chip_raw)                     # (H, W, 3) float
            overlay = rgb.copy()
            green = pred == 1
            overlay[green] = (1 - ALPHA) * rgb[green] + ALPHA * GREEN_TINT
            overlay[~green] = (1 - ALPHA) * rgb[~green] + ALPHA * RED_TINT
            overlay = np.clip(overlay, 0, 255).astype(np.uint8)
            Image.fromarray(overlay, mode="RGB").save(
                os.path.join(PRED_DIR, f"{tile_id}_pred.png"))

            iou, dice = tile_metrics(pred, true)
            n_px = pred.size
            rows.append({
                "tile_id":              tile_id,
                "iou":                 iou,
                "dice":                dice,
                "green_pixel_pct_pred": float(pred.sum()) / n_px * 100.0,
                "green_pixel_pct_true": float(true.sum()) / n_px * 100.0,
            })

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_CSV, index=False)
    print(f"Wrote {PRED_DIR} ({len(results)} predictions)")
    print(f"Wrote {RESULTS_CSV} ({len(results)} rows)")
    print(f"Mean IoU : {results['iou'].mean():.4f}")
    print(f"Mean Dice: {results['dice'].mean():.4f}")
    print(f"Mean predicted green coverage: "
          f"{results['green_pixel_pct_pred'].mean():.2f}%")


if __name__ == "__main__":
    main()
