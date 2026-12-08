"""
14_train_multiclass_unet.py
---------------------------
Trains a 5-class pure-PyTorch U-Net on the 10 RAW Sentinel-2 reflectance
bands (B2..B12, deliberately excluding precomputed NDVI band 10 so there
is no index leakage) using the spatial checkerboard split in
data/multiclass_index.csv.

Classes:
  0 : built_up
  1 : dense_canopy
  2 : sparse_veg
  3 : water
  4 : bare_soil

Outputs:
  models/mc_norm_stats.npy
  models/unet_mc_best.pth
  models/unet_mc_train_log.csv
  models/unet_mc_training_curves.png

Usage:
  python 14_train_multiclass_unet.py
"""

import csv
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INDEX_CSV = os.path.join("data", "multiclass_index.csv")
MODEL_DIR = "models"
NORM_STATS = os.path.join(MODEL_DIR, "mc_norm_stats.npy")
BEST_MODEL = os.path.join(MODEL_DIR, "unet_mc_best.pth")
LOG_CSV = os.path.join(MODEL_DIR, "unet_mc_train_log.csv")
CURVE_PNG = os.path.join(MODEL_DIR, "unet_mc_training_curves.png")

NUM_BANDS = 10      # B2..B12 only (exclude NDVI band 10)
NUM_CLASSES = 5
BASE_CH = 24
BATCH_SIZE = 8
NUM_EPOCHS = 15
LR = 8e-4
WEIGHT_DECAY = 1e-4
SEED = 42

CLASS_NAMES = ["built_up", "dense_canopy", "sparse_veg", "water", "bare_soil"]

BG_COLOR = "#0E1117"
AX_COLOR = "#161B22"
GRID_COLOR = "#263042"
TEXT_COLOR = "#F1F5F9"
MUTED_COLOR = "#94A3B8"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_train_stats(records):
    means, stds = [], []
    for rec in records:
        p = str(rec["npy_path"]).replace("\\", os.sep)
        chip = np.nan_to_num(np.load(p)[:NUM_BANDS].astype(np.float32), nan=0.0)
        flat = chip.reshape(NUM_BANDS, -1)
        means.append(flat.mean(axis=1))
        stds.append(flat.std(axis=1))
    mean = np.stack(means).mean(axis=0)
    std = np.stack(stds).mean(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return {"mean": mean, "std": std}


def compute_class_weights(records):
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for rec in records:
        mp = str(rec["mc_mask_path"]).replace("\\", os.sep)
        m = np.load(mp)
        counts += np.bincount(m.ravel(), minlength=NUM_CLASSES)
    freq = counts / np.maximum(counts.sum(), 1.0)
    # Smoothed inverse square-root weighting (caps Water weight cleanly)
    weights = 1.0 / np.sqrt(np.maximum(freq, 1e-4))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32), counts


class MultiClassSegDataset(Dataset):
    """10-band raw S2 chip + 5-class uint8 mask with optional dihedral augmentation."""

    def __init__(self, records, stats, augment=False):
        self.records = records
        self.mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
        self.std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        p = str(rec["npy_path"]).replace("\\", os.sep)
        mp = str(rec["mc_mask_path"]).replace("\\", os.sep)

        chip = np.nan_to_num(np.load(p)[:NUM_BANDS].astype(np.float32), nan=0.0)
        chip = (chip - self.mean) / self.std
        mask = np.load(mp).astype(np.int64)

        if self.augment:
            if random.random() < 0.5:
                chip = np.flip(chip, axis=2).copy()
                mask = np.flip(mask, axis=1).copy()
            if random.random() < 0.5:
                chip = np.flip(chip, axis=1).copy()
                mask = np.flip(mask, axis=0).copy()
            k = random.randint(0, 3)
            if k:
                chip = np.rot90(chip, k=k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k=k, axes=(0, 1)).copy()

        return torch.tensor(chip, dtype=torch.float32), torch.tensor(mask, dtype=torch.long)


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class MultiClassUNet(nn.Module):
    def __init__(self, in_ch=NUM_BANDS, num_classes=NUM_CLASSES, base=BASE_CH):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16
        self.enc1 = DoubleConv(in_ch, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.bottleneck = DoubleConv(c4, c5)

        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1)

        self.pool = nn.MaxPool2d(2)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def soft_macro_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    target_1h = F.one_hot(target, num_classes=NUM_CLASSES).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * target_1h).sum(dim=dims)
    denom = probs.sum(dim=dims) + target_1h.sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def batch_confusion_stats(preds: np.ndarray, target: np.ndarray):
    inter = np.zeros(NUM_CLASSES, dtype=np.float64)
    union = np.zeros(NUM_CLASSES, dtype=np.float64)
    pred_sum = np.zeros(NUM_CLASSES, dtype=np.float64)
    true_sum = np.zeros(NUM_CLASSES, dtype=np.float64)
    for c in range(NUM_CLASSES):
        p = preds == c
        t = target == c
        i = float(np.logical_and(p, t).sum())
        inter[c] += i
        union[c] += float(np.logical_or(p, t).sum())
        pred_sum[c] += float(p.sum())
        true_sum[c] += float(t.sum())
    return inter, union, pred_sum, true_sum


def save_curves(log_rows):
    epochs = [r["epoch"] for r in log_rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), facecolor=BG_COLOR)
    for ax in (ax1, ax2):
        ax.set_facecolor(AX_COLOR)
        ax.tick_params(colors=TEXT_COLOR)
        ax.xaxis.label.set_color(TEXT_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)
        ax.title.set_color(TEXT_COLOR)
        for sp in ax.spines.values():
            sp.set_color(GRID_COLOR)
        ax.grid(True, color=GRID_COLOR, linestyle="--", alpha=0.6)

    ax1.plot(epochs, [r["train_loss"] for r in log_rows], color="#60a5fa", lw=2, label="Train Loss")
    ax1.plot(epochs, [r["val_loss"] for r in log_rows], color="#f59e0b", lw=2, label="Val Loss")
    ax1.set_title("5-Class U-Net Loss (10 Raw Bands)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("0.5*CE + 0.5*MacroDice")
    ax1.legend(facecolor=BG_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    ax2.plot(epochs, [r["val_macro_dice"] for r in log_rows], color="#34d399", lw=2, label="Val Macro Dice")
    ax2.plot(epochs, [r["val_macro_iou"] for r in log_rows], color="#38bdf8", lw=2, label="Val Macro IoU")
    ax2.plot(epochs, [r["val_pixel_acc"] for r in log_rows], color="#a78bfa", lw=1.6, linestyle="--", label="Val Pixel Acc")
    ax2.set_title("Spatial-Val Metrics (Held-Out Fold 0)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.02)
    ax2.legend(facecolor=BG_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    fig.suptitle("5-Class Land Cover U-Net (No NDVI Leakage, Spatial CV)", color=TEXT_COLOR, fontsize=12.5)
    plt.tight_layout()
    plt.savefig(CURVE_PNG, dpi=150, facecolor=BG_COLOR)
    plt.close()


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(INDEX_CSV)
    train_recs = df[df["split"] == "train"].to_dict("records")
    val_recs = df[df["split"] == "val"].to_dict("records")

    stats = compute_train_stats(train_recs)
    np.save(NORM_STATS, stats)

    class_weights, counts = compute_class_weights(train_recs)
    print(f"[INFO] Device={device} | Train={len(train_recs)} | Spatial-Val={len(val_recs)}")
    print(f"[INFO] Class weights: {[round(float(w), 2) for w in class_weights]}")

    train_ds = MultiClassSegDataset(train_recs, stats, augment=True)
    val_ds = MultiClassSegDataset(val_recs, stats, augment=False)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = MultiClassUNet(in_ch=NUM_BANDS, num_classes=NUM_CLASSES, base=BASE_CH).to(device)
    ce_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=NUM_EPOCHS)

    best_dice = -1.0
    log_rows = []
    print(f"\n{'Ep':>3}  {'TrLoss':>7}  {'VaLoss':>7}  {'VaAcc':>6}  {'mIoU':>6}  {'mDice':>6}")
    print("-" * 46)

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = 0.5 * ce_fn(logits, y) + 0.5 * soft_macro_dice_loss(logits, y)
            loss.backward()
            opt.step()
            tr_loss += loss.item()
        tr_loss /= max(len(train_dl), 1)
        sched.step()

        model.eval()
        va_loss = 0.0
        inter = np.zeros(NUM_CLASSES, dtype=np.float64)
        union = np.zeros(NUM_CLASSES, dtype=np.float64)
        p_sum = np.zeros(NUM_CLASSES, dtype=np.float64)
        t_sum = np.zeros(NUM_CLASSES, dtype=np.float64)
        correct_px = 0
        total_px = 0

        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = 0.5 * ce_fn(logits, y) + 0.5 * soft_macro_dice_loss(logits, y)
                va_loss += loss.item()
                preds = logits.argmax(dim=1).cpu().numpy()
                tgt = y.cpu().numpy()
                correct_px += int((preds == tgt).sum())
                total_px += int(tgt.size)
                bi, bu, bp, bt = batch_confusion_stats(preds, tgt)
                inter += bi
                union += bu
                p_sum += bp
                t_sum += bt

        va_loss /= max(len(val_dl), 1)
        ious = inter / np.maximum(union, 1.0)
        dices = (2.0 * inter) / np.maximum(p_sum + t_sum, 1.0)
        macro_iou = float(ious.mean())
        macro_dice = float(dices.mean())
        pix_acc = correct_px / max(total_px, 1)

        print(f"{epoch:>3}  {tr_loss:>7.4f}  {va_loss:>7.4f}  {pix_acc*100:>5.1f}%  {macro_iou:>6.3f}  {macro_dice:>6.3f}")
        log_rows.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            "val_pixel_acc": round(pix_acc, 5),
            "val_macro_iou": round(macro_iou, 5),
            "val_macro_dice": round(macro_dice, 5),
        })

        if macro_dice > best_dice:
            best_dice = macro_dice
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_macro_dice": macro_dice,
                "val_macro_iou": macro_iou,
                "val_pixel_acc": pix_acc,
                "per_class_iou": [round(float(v), 4) for v in ious],
                "per_class_dice": [round(float(v), 4) for v in dices],
                "num_bands": NUM_BANDS,
                "num_classes": NUM_CLASSES,
                "base_ch": BASE_CH,
                "classes": CLASS_NAMES,
            }, BEST_MODEL)

    with open(LOG_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)

    save_curves(log_rows)
    print(f"\n[INFO] Best spatial-val Macro Dice: {best_dice:.4f} -> {BEST_MODEL}")


if __name__ == "__main__":
    main()
