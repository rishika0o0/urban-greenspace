"""
07_ward_analysis.py
-------------------
Approximate BBMP ward green-cover overlay for the Bengaluru green space
classifier.

Ten approximate ward rectangles tile the AOI [77.45-77.75, 12.83-13.14]
(nudged so no two polygons overlap; tiles outside every polygon are simply
unassigned). Tile centroids from data/chip_index.csv are spatially joined
to the ward polygons with geopandas, each ward is ranked by green cover
percentage (green tiles / total tiles), and the results are written to:

  data/ward_analysis.csv       (ward_name, total_tiles, green_tiles,
                                green_cover_pct, rank)
  data/ward_boundaries.geojson (ward polygons + the same stat columns)

Usage:
  python 07_ward_analysis.py
"""

import os

import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

INDEX_CSV    = os.path.join("data", "chip_index.csv")
OUT_CSV      = os.path.join("data", "ward_analysis.csv")
OUT_GEOJSON  = os.path.join("data", "ward_boundaries.geojson")

# Approximate BBMP ward rectangles (lon, lat corner lists), non-overlapping.
WARDS = {
    "Yelahanka":       [[77.50, 13.05], [77.66, 13.05], [77.66, 13.14], [77.50, 13.14]],
    "Hebbal":          [[77.55, 12.99], [77.65, 12.99], [77.65, 13.05], [77.55, 13.05]],
    "Malleshwaram":    [[77.55, 12.96], [77.60, 12.96], [77.60, 12.99], [77.55, 12.99]],
    "Rajajinagar":     [[77.50, 12.90], [77.55, 12.90], [77.55, 12.99], [77.50, 12.99]],
    "Whitefield":       [[77.66, 12.95], [77.75, 12.95], [77.75, 13.05], [77.66, 13.05]],
    "Indiranagar":     [[77.62, 12.95], [77.66, 12.95], [77.66, 12.99], [77.62, 12.99]],
    "Koramangala":     [[77.60, 12.92], [77.66, 12.92], [77.66, 12.95], [77.60, 12.95]],
    "Jayanagar":       [[77.55, 12.86], [77.60, 12.86], [77.60, 12.96], [77.55, 12.96]],
    "BTM Layout":      [[77.60, 12.88], [77.66, 12.88], [77.66, 12.92], [77.60, 12.92]],
    "Electronic City": [[77.60, 12.83], [77.75, 12.83], [77.75, 12.88], [77.60, 12.88]],
}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def main():
    gdf_wards = gpd.GeoDataFrame(
        {"ward_name": list(WARDS.keys())},
        geometry=[Polygon(corners) for corners in WARDS.values()],
        crs="EPSG:4326",
    )

    df = pd.read_csv(INDEX_CSV)

    # Tile centroids (lon, lat)
    df["lon"] = (df["left"] + df["right"]) / 2.0
    df["lat"] = (df["top"] + df["bottom"]) / 2.0
    gdf_tiles = gpd.GeoDataFrame(
        df[["tile_id", "label"]],
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )

    joined = gpd.sjoin(
        gdf_tiles, gdf_wards, how="inner", predicate="within"
    )

    rows = []
    for name in WARDS:
        tiles = joined[joined["ward_name"] == name]
        total = len(tiles)
        green = int((tiles["label"] == "green").sum())
        rows.append({
            "ward_name":       name,
            "total_tiles":     total,
            "green_tiles":     green,
            "green_cover_pct": round(100.0 * green / total, 2) if total else 0.0,
        })

    out = pd.DataFrame(rows).sort_values(
        ["green_cover_pct", "total_tiles"], ascending=[False, False]
    ).reset_index(drop=True)
    out["rank"] = out.index + 1

    out.to_csv(OUT_CSV, index=False)

    gdf_out = gdf_wards.merge(
        out[["ward_name", "total_tiles", "green_tiles",
             "green_cover_pct", "rank"]],
        on="ward_name",
    )
    gdf_out.to_file(OUT_GEOJSON, driver="GeoJSON")

    n_assigned = len(joined)
    print(f"Wrote {OUT_CSV} ({len(out)} wards)")
    print(f"Wrote {OUT_GEOJSON} ({len(gdf_out)} features)")
    print(f"Tiles assigned to a ward: {n_assigned} / {len(df)}")
    print("\nWard green cover ranking (high -> low):")
    for _, r in out.iterrows():
        print(f"  #{r['rank']:2d}  {r['ward_name']:16s} "
              f"{r['green_cover_pct']:5.1f}%  "
              f"({r['green_tiles']}/{r['total_tiles']} tiles)")


if __name__ == "__main__":
    main()
