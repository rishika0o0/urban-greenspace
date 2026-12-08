"""
15_predict_multiclass_unet.py
-----------------------------
Runs the trained 10-band 5-class U-Net (models/unet_mc_best.pth) over all
169 chips, saves per-tile class masks and overlays, computes per-tile and
aggregate Spatial-Val metrics, and exports a 5x5 normalised confusion matrix
and per-class IoU chart (models/unet_mc_confusion.png).

Outputs:
  data/unet_mc_predictions/<tile_id>_mc_pred.npy
  data/unet_mc_predictions/<tile_id>_mc_pred.png
  data/unet_mc_results.csv
  models/unet_mc_confusion.png

Usage:
  python 15_predict_multiclass_unet.py
"""

import importlib.util as _ilu
import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_spec = _ilu.spec_from_file_location("_mc_mod", "14_train_multiclass_unet.py")
_mc_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mc_mod)
MultiClassUNet = _mc_mod.MultiClassUNet

INDEX_CSV = os.path.join("data", "multiclass_index.csv")
NORM_STATS = os.path.join("models", "mc_norm_stats.npy")
BEST_MODEL = os.path.join("models", "unet_mc_best.pth")
OUT_DIR = os.path.join("data", "unet_mc_predictions")
OUT_CSV = os.path.join("data", "unet_mc_results.csv")
CONF_PNG = os.path.join("models", "unet_mc_confusion.png")

NUM_BANDS = 10
NUM_CLASSES = 5
CLASS_NAMES = ["Built-up", "Dense Canopy", "Sparse Veg", "Water", "Bare Soil"]

PALETTE = np.array([
    [100, 116, 139],  # 0: Built-up
    [22,  163, 74],   # 1: Dense Canopy
    [134, 239, 172],  # 2: Sparse Veg
    [2,   132, 199],  # 3: Water
    [217, 119, 6],    # 4: Bare Soil
], dtype=np.float32)

BG_COLOR = "#0E1117"
AX_COLOR = "#161B22"
TEXT_COLOR = "#F1F5F9"
GRID_COLOR = "#263042"


def make_rgb(chip: np.ndarray) -> np.ndarray:
    """True-colour B4/B3/B2 percentile stretch -> uint8 (H, W, 3)."""
    rgb = np.stack([chip[2], chip[1], chip[0]], axis=-1)
    out = np.zeros_like(rgb, dtype=np.uint8)
    for c in range(3):
        ch = rgb[..., c]
        valid = ch[ch > 0]
        if valid.size == 0:
            continue
        lo, hi = np.percentile(valid, (2, 98))
        out[..., c] = np.clip((ch - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    return out


def save_confusion_figure(cm_val: np.ndarray, class_ious: np.ndarray, class_dices: np.ndarray):
    from matplotlib.colors import LinearSegmentedColormap
    dark_emerald = LinearSegmentedColormap.from_list(
        "dark_emerald", ["#161B22", "#064e3b", "#10b981", "#6ee7b7"]
    )
    cm_norm = cm_val / np.maximum(cm_val.sum(axis=1, keepdims=True), 1.0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor=BG_COLOR)

    # Left: Normalized Confusion Matrix (Spatial Val Fold 0)
    ax1.set_facecolor(AX_COLOR)
    im = ax1.imshow(cm_norm, cmap=dark_emerald, vmin=0.0, vmax=1.0)
    ax1.set_title("Spatial-Val Confusion Matrix (10-Band U-Net)", color=TEXT_COLOR, fontsize=11.5, fontweight="bold")
    ax1.set_xticks(range(NUM_CLASSES))
    ax1.set_yticks(range(NUM_CLASSES))
    ax1.set_xticklabels(CLASS_NAMES, rotation=28, ha="right", color=TEXT_COLOR, fontsize=9)
    ax1.set_yticklabels(CLASS_NAMES, color=TEXT_COLOR, fontsize=9)
    ax1.set_xlabel("Predicted Class", color=TEXT_COLOR)
    ax1.set_ylabel("Reference Class", color=TEXT_COLOR)
    ax1.tick_params(colors="#94A3B8")
    for sp in ax1.spines.values():
        sp.set_color(GRID_COLOR)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            v = cm_norm[i, j]
            ax1.text(j, i, f"{v*100:.1f}%", ha="center", va="center",
                     color="#091318" if v > 0.55 else TEXT_COLOR, fontsize=8.5, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=TEXT_COLOR)
    cbar.outline.set_edgecolor(GRID_COLOR)

    # Right: Per-Class IoU & Dice bars
    ax2.set_facecolor(AX_COLOR)
    y = np.arange(NUM_CLASSES)
    h = 0.36
    ax2.barh(y - h / 2, class_ious, height=h, color="#38bdf8", label="IoU")
    ax2.barh(y + h / 2, class_dices, height=h, color="#34d399", label="Dice / F1")
    ax2.set_yticks(y)
    ax2.set_yticklabels(CLASS_NAMES, color=TEXT_COLOR, fontsize=9.5)
    ax2.set_xlim(0, 1.08)
    ax2.set_xlabel("Score (Held-Out Spatial Validation)", color=TEXT_COLOR)
    ax2.set_title("Per-Class Segmentation Performance", color=TEXT_COLOR, fontsize=11.5, fontweight="bold")
    ax2.tick_params(colors="#94A3B8")
    ax2.grid(True, axis="x", color=GRID_COLOR, linestyle="--", alpha=0.6)
    for sp in ax2.spines.values():
        sp.set_color(GRID_COLOR)
    for idx in range(NUM_CLASSES):
        ax2.text(class_ious[idx] + 0.015, idx - h / 2, f"{class_ious[idx]:.2f}", va="center", color="#7dd3fc", fontsize=8.5)
        ax2.text(class_dices[idx] + 0.015, idx + h / 2, f"{class_dices[idx]:.2f}", va="center", color="#86efac", fontsize=8.5)
    ax2.legend(facecolor=BG_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, loc="lower right")

    plt.tight_layout()
    plt.savefig(CONF_PNG, dpi=150, facecolor=BG_COLOR)
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stats = np.load(NORM_STATS, allow_pickle=True).item()
    mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]

    ckpt = torch.load(BEST_MODEL, map_location=device, weights_only=False)
    base_ch = int(ckpt.get("base_ch", 24))
    model = MultiClassUNet(in_ch=NUM_BANDS, num_classes=NUM_CLASSES, base=base_ch).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    df = pd.read_csv(INDEX_CSV)
    rows = []
    cm_val = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)
    val_inter = np.zeros(NUM_CLASSES, dtype=np.float64)
    val_union = np.zeros(NUM_CLASSES, dtype=np.float64)
    val_p = np.zeros(NUM_CLASSES, dtype=np.float64)
    val_t = np.zeros(NUM_CLASSES, dtype=np.float64)

    with torch.no_grad():
        for _, rec in df.iterrows():
            tid = rec["tile_id"]
            chip_raw = np.nan_to_num(np.load(str(rec["npy_path"]).replace("\\", os.sep)).astype(np.float32), nan=0.0)
            chip_10 = (chip_raw[:NUM_BANDS] - mean) / std
            x = torch.tensor(chip_10[None], dtype=torch.float32, device=device)
            pred = model(x).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            true = np.load(str(rec["mc_mask_path"]).replace("\\", os.sep)).astype(np.uint8)

            pred_npy = os.path.join(OUT_DIR, f"{tid}_mc_pred.npy").replace("\\", "/")
            pred_png = os.path.join(OUT_DIR, f"{tid}_mc_pred.png").replace("\\", "/")
            np.save(pred_npy, pred)

            rgb = make_rgb(chip_raw).astype(np.float32)
            overlay = np.clip(0.5 * rgb + 0.5 * PALETTE[pred], 0, 255).astype(np.uint8)
            Image.fromarray(overlay, mode="RGB").save(pred_png)

            ious, dices = [], []
            for c in range(NUM_CLASSES):
                pm = pred == c
                tm = true == c
                inter = float(np.logical_and(pm, tm).sum())
                union = float(np.logical_or(pm, tm).sum())
                denom = float(pm.sum() + tm.sum())
                if union > 0:
                    ious.append(inter / union)
                    dices.append(2.0 * inter / denom)
                else:
                    ious.append(np.nan)
                    dices.append(np.nan)
                if rec["split"] == "val":
                    val_inter[c] += inter
                    val_union[c] += union
                    val_p[c] += float(pm.sum())
                    val_t[c] += float(tm.sum())

            if rec["split"] == "val":
                idx_pair = true.ravel().astype(np.int64) * NUM_CLASSES + pred.ravel().astype(np.int64)
                cm_val += np.bincount(idx_pair, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

            counts = np.bincount(pred.ravel(), minlength=NUM_CLASSES)
            tot = float(pred.size)
            row = {
                "tile_id": tid,
                "spatial_fold": int(rec["spatial_fold"]),
                "split": rec["split"],
                "pixel_acc": round(float((pred == true).mean()), 4),
                "macro_iou": round(float(np.nanmean(ious)), 4),
                "macro_dice": round(float(np.nanmean(dices)), 4),
                "pred_npy_path": pred_npy,
                "pred_png_path": pred_png,
            }
            for c, cname in enumerate(["built_up", "dense_canopy", "sparse_veg", "water", "bare_soil"]):
                row[f"iou_{cname}"] = round(float(ious[c]), 4) if not np.isnan(ious[c]) else ""
                row[f"pred_pct_{cname}"] = round(counts[c] / tot * 100.0, 2)
            rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)

    val_ious = val_inter / np.maximum(val_union, 1.0)
    val_dices = (2.0 * val_inter) / np.maximum(val_p + val_t, 1.0)
    save_confusion_figure(cm_val, val_ious, val_dices)

    print(f"[INFO] Saved 5-class predictions -> {OUT_DIR} & {OUT_CSV}")
    print(f"[INFO] Spatial-Val Macro IoU={val_ious.mean():.4f} | Macro Dice={val_dices.mean():.4f}")
    for c, name in enumerate(CLASS_NAMES):
        print(f"  {name:14s}: IoU={val_ious[c]:.3f}, Dice={val_dices[c]:.3f}")


if __name__ == "__main__":
    main()
