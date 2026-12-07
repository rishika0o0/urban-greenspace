"""
11_train_unet.py
----------------
Trains a pure-PyTorch U-Net for pixel-level green canopy segmentation
on the Bengaluru Sentinel-2 chips.

Architecture (all Conv2d 3x3, padding 1, GroupNorm+ReLU):
  Encoder : 11 -> 64 -> 128 -> 256 -> 512 (4 levels, MaxPool2d between)
  Bottleneck: 1024
  Decoder : 1024 -> 512 -> 256 -> 128 -> 64 (transposed convs + skip cat)
  Head    : Conv2d(64, 1, kernel 1) + Sigmoid

Training:
  Loss      : 0.5 * BCE + 0.5 * (1 - soft Dice)
  Optimiser : Adam, lr 1e-4
  Epochs    : 20
  Split     : 80/20 (seed 42), per-band normalisation from
              models/norm_stats.npy (ResNet pipeline stats)
  Selection : best validation Dice -> models/unet_best.pth

Outputs:
  models/unet_best.pth           <- best weights by validation Dice
  models/unet_train_log.csv       <- per-epoch metrics
  models/unet_training_curves.png <- loss + Dice curves

Usage:
  python 11_train_unet.py
"""

import os
import csv
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

CHIP_CSV     = os.path.join("data", "chip_index.csv")
NORM_STATS   = os.path.join("models", "norm_stats.npy")
MODEL_DIR    = "models"
BEST_MODEL   = os.path.join(MODEL_DIR, "unet_best.pth")
LOG_CSV      = os.path.join(MODEL_DIR, "unet_train_log.csv")
CURVE_PNG    = os.path.join(MODEL_DIR, "unet_training_curves.png")

NUM_BANDS    = 11
TILE_SIZE    = 256
BATCH_SIZE   = 8
NUM_EPOCHS   = 20
LR           = 1e-4
VAL_SPLIT    = 0.2
SEED         = 42

BG_COLOR    = "#1E1E2E"
GRID_COLOR  = "#1E293B"
TEXT_COLOR  = "#E0E0E0"
MUTED_COLOR = "#94a3b8"

os.makedirs(MODEL_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SegDataset(Dataset):
    """(11, 256, 256) normalised chip + (256, 256) binary NDVI mask."""

    def __init__(self, records, stats):
        self.records = records
        self.mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
        self.std  = np.asarray(stats["std"],  dtype=np.float32)[:, None, None]

    def __len__(self):
        return len(self.records)

    def _load_chip(self, path):
        p = str(path).replace("\\", os.sep)
        if not os.path.exists(p):
            p = os.path.join(".", p)
        chip = np.load(p).astype(np.float32)
        return np.nan_to_num(chip, nan=0.0)

    def __getitem__(self, idx):
        rec = self.records[idx]
        chip = self._load_chip(rec["npy_path"])
        chip = (chip - self.mean) / self.std

        mpath = str(rec["mask_path"]).replace("\\", os.sep)
        if not os.path.exists(mpath):
            mpath = os.path.join(".", mpath)
        mask = np.load(mpath).astype(np.float32)   # (H, W) 0/1

        return (torch.tensor(chip, dtype=torch.float32),
                torch.tensor(mask, dtype=torch.float32))


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """(Conv2d -> GroupNorm -> ReLU) x 2."""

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


class UNet(nn.Module):
    """4-level encoder / bottleneck / 4-level decoder U-Net."""

    def __init__(self, in_ch=NUM_BANDS, base=64):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16

        # Encoder
        self.enc1 = DoubleConv(in_ch, c1)      # 64
        self.enc2 = DoubleConv(c1, c2)         # 128
        self.enc3 = DoubleConv(c2, c3)         # 256
        self.enc4 = DoubleConv(c3, c4)         # 512

        # Bottleneck
        self.bottleneck = DoubleConv(c4, c5)   # 1024

        # Decoder
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1)

        self.pool = nn.MaxPool2d(2)

        # Head
        self.head = nn.Conv2d(c1, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.sigmoid(self.head(d1))


# ---------------------------------------------------------------------------
# Loss & metrics
# ---------------------------------------------------------------------------

def dice_loss(prob, target, eps=1.0):
    """Soft dice loss for (N, 1, H, W) probability maps."""
    prob = prob.view(prob.size(0), -1)
    target = target.view(target.size(0), -1)
    inter = (prob * target).sum(dim=1)
    union = prob.sum(dim=1) + target.sum(dim=1)
    dice = (2.0 * inter + eps) / (union + eps)
    return (1.0 - dice).mean()


def combined_loss(logits_free_prob, target):
    """0.5 * BCE + 0.5 * (1 - Dice). Inputs are sigmoid probabilities."""
    bce = F.binary_cross_entropy(logits_free_prob, target)
    dsc = dice_loss(logits_free_prob, target)
    return 0.5 * bce + 0.5 * dsc, bce.item(), dsc.item()


@torch.no_grad()
def evaluate(model, loader, device):
    """Aggregate pixel-level IoU / Dice over a split."""
    model.eval()
    tp = fp = fn = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        prob = model(x)[:, 0]
        pred = (prob > 0.5).float()
        tp += float((pred * y).sum())
        fp += float((pred * (1 - y)).sum())
        fn += float(((1 - pred) * y).sum())
    iou = tp / (tp + fp + fn + 1e-8)
    dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
    return iou, dice


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------

def plot_curves(log_rows):
    epochs = [r["epoch"] for r in log_rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=110)
    fig.set_facecolor(BG_COLOR)
    for ax in (ax1, ax2):
        ax.set_facecolor(BG_COLOR)
        ax.tick_params(colors=MUTED_COLOR)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        ax.grid(True, color=GRID_COLOR, linewidth=0.6, alpha=0.7)
        ax.set_xlabel("Epoch", color=TEXT_COLOR)

    ax1.plot(epochs, [r["train_loss"] for r in log_rows], color="#4CAF50",
             label="train")
    ax1.plot(epochs, [r["val_loss"] for r in log_rows], color="#ef4444",
             label="val")
    ax1.set_title("Loss (0.5 BCE + 0.5 Dice)", color=TEXT_COLOR, fontsize=11)
    ax1.legend(facecolor="#12121E", edgecolor=GRID_COLOR,
               labelcolor=TEXT_COLOR)

    ax2.plot(epochs, [r["val_dice"] for r in log_rows], color="#4CAF50",
             label="val Dice")
    ax2.plot(epochs, [r["val_iou"] for r in log_rows], color="#3b82f6",
             label="val IoU")
    ax2.set_title("Validation IoU / Dice", color=TEXT_COLOR, fontsize=11)
    ax2.legend(facecolor="#12121E", edgecolor=GRID_COLOR,
               labelcolor=TEXT_COLOR)

    fig.tight_layout()
    fig.savefig(CURVE_PNG, facecolor=BG_COLOR)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def main():
    import pandas as pd

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    stats = np.load(NORM_STATS, allow_pickle=True).item()

    df = pd.read_csv(CHIP_CSV)
    records = df.to_dict("records")

    rng = random.Random(SEED)
    shuffled = records[:]
    rng.shuffle(shuffled)
    split = int(len(shuffled) * (1 - VAL_SPLIT))
    train_records = shuffled[:split]
    val_records   = shuffled[split:]
    print(f"[INFO] Train: {len(train_records)}  |  Val: {len(val_records)}")

    train_ds = SegDataset(train_records, stats)
    val_ds   = SegDataset(val_records, stats)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                           num_workers=0)
    val_dl   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=0)

    model = UNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] U-Net parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_dice = -1.0
    log_rows = []

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running = 0.0
        running_bce = 0.0
        running_dsc = 0.0
        n_batches = 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            y = y[:, None, :, :]                      # (N, 1, H, W)

            optimizer.zero_grad()
            prob = model(x)
            loss, bce_v, dsc_v = combined_loss(prob, y)
            loss.backward()
            optimizer.step()

            running += loss.item()
            running_bce += bce_v
            running_dsc += dsc_v
            n_batches += 1

        model.eval()
        val_running = 0.0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                prob = model(x)
                l, _, _ = combined_loss(prob, y[:, None, :, :])
                val_running += l.item()
        val_loss = val_running / max(len(val_dl), 1)

        val_iou, val_dice = evaluate(model, val_dl, device)

        row = {
            "epoch":      epoch,
            "train_loss": running / max(n_batches, 1),
            "train_bce":  running_bce / max(n_batches, 1),
            "train_dice": 1.0 - running_dsc / max(n_batches, 1),
            "val_loss":   val_loss,
            "val_iou":    val_iou,
            "val_dice":   val_dice,
        }
        log_rows.append(row)
        print(f"[{epoch:02d}/{NUM_EPOCHS}] "
              f"train_loss={row['train_loss']:.4f} "
              f"val_loss={val_loss:.4f} "
              f"val_iou={val_iou:.4f} val_dice={val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_dice": val_dice,
                "val_iou": val_iou,
            }, BEST_MODEL)
            print(f"      saved best -> {BEST_MODEL}")

    with open(LOG_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"Wrote {LOG_CSV} ({len(log_rows)} epochs)")

    plot_curves(log_rows)
    print(f"Wrote {CURVE_PNG}")
    print(f"Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
