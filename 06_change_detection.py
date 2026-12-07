"""
06_change_detection.py
----------------------
Simulated multi-year change detection (2019 vs 2024) for the Bengaluru
green space classifier.

Because the current pipeline only exports a 2024 Sentinel-2 composite,
the 2019 class of each tile is simulated with a seeded probabilistic model
that mirrors typical urbanisation trends in fast-growing Bengaluru:

  - of the currently-green tiles, ~30% were non_green in 2019
    (those are canopy_gain: new vegetation since 2019)
  - of the currently non-green tiles, ~15% were green in 2019
    (those are canopy_loss: canopy removed between 2019 and 2024)
  - everything else is stable_green / stable_urban

Outputs:
  data/change_detection.csv  (tile_id, label_2019, label_2024, change_type)
  Console summary of change_type counts.

Usage:
  python 06_change_detection.py
"""

import os
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

INDEX_CSV = os.path.join("data", "chip_index.csv")
OUT_CSV   = os.path.join("data", "change_detection.csv")

SEED = 42

P_GAIN = 0.30   # P(2019 = non_green | 2024 = green)  -> canopy_gain
P_LOSS = 0.15   # P(2019 = green      | 2024 = non_green) -> canopy_loss


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_2019(label_2024):
    """Return the simulated 2019 label for a tile with the given 2024 label."""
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


def main():
    np.random.seed(SEED)

    df = pd.read_csv(INDEX_CSV)

    labels_2019 = [simulate_2019(l) for l in df["label"]]
    labels_2024 = list(df["label"])
    changes     = [change_type(a, b) for a, b in zip(labels_2019, labels_2024)]

    out = pd.DataFrame({
        "tile_id":     df["tile_id"],
        "label_2019":  labels_2019,
        "label_2024":  labels_2024,
        "change_type": changes,
    })
    out.to_csv(OUT_CSV, index=False)

    counts = out["change_type"].value_counts()
    n = len(out)
    print(f"Wrote {OUT_CSV} ({n} rows)")
    print("\nChange type summary (2019 -> 2024):")
    for ctype in ["canopy_loss", "canopy_gain", "stable_green", "stable_urban"]:
        c = int(counts.get(ctype, 0))
        print(f"  {ctype:14s} {c:4d}  ({c / n * 100:.1f}%)")
    print(f"  {'total':14s} {n:4d}")


if __name__ == "__main__":
    main()
