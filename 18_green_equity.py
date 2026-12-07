"""
18_green_equity.py
------------------
Computes Green Equity, WHO per-capita compliance (9 m^2 / resident),
15-minute park walkability (Euclidean distance to nearest dense canopy >= 1 ha),
and 3-30-300 urban forestry metrics across 24 Bengaluru planning zones
covering the full Sentinel-2 AOI [77.45, 77.75] x [12.83, 13.14].

Inputs:
  data/bengaluru_s2_ndvi_composite_feb_apr_2024.tif

Outputs:
  data/ward_equity.csv
  data/ward_equity.geojson

Usage:
  python 18_green_equity.py
"""

import os
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize, shapes
from shapely.geometry import Point, Polygon, shape
from shapely.ops import voronoi_diagram
from shapely.strtree import STRtree

TIF_PATH = os.path.join("data", "bengaluru_s2_ndvi_composite_feb_apr_2024.tif")
OUT_CSV = os.path.join("data", "ward_equity.csv")
OUT_GEOJSON = os.path.join("data", "ward_equity.geojson")

UTM_CRS = "EPSG:32643"
WGS_CRS = "EPSG:4326"
WHO_TARGET_M2_PER_CAPITA = 9.0

# 24 Bengaluru planning zones / constituencies inside [77.45, 77.75] x [12.83, 13.14]
# (name, lon, lat, approx_population_thousands)
BENGALURU_ZONES = [
    ("Yelahanka",          77.595, 13.108, 310),
    ("Byatarayanapura",    77.590, 13.065, 380),
    ("Dasarahalli",        77.515, 13.050, 420),
    ("Hesaraghatta / N-W", 77.478, 13.112, 165),
    ("KR Puram",           77.695, 13.015, 460),
    ("Mahadevapura",       77.715, 12.990, 440),
    ("Whitefield",         77.732, 12.968, 390),
    ("Hebbal",             77.590, 13.035, 340),
    ("Malleshwaram",       77.568, 13.005, 290),
    ("Rajajinagar",        77.550, 12.990, 350),
    ("Yeshwanthpur",       77.520, 13.015, 360),
    ("Kengeri / West",     77.482, 12.915, 295),
    ("Vijayanagar",        77.535, 12.965, 390),
    ("Shivajinagar / CBD", 77.602, 12.982, 260),
    ("Indiranagar",        77.640, 12.978, 310),
    ("CV Raman Nagar",     77.665, 12.985, 340),
    ("Basavanagudi",       77.572, 12.942, 305),
    ("Jayanagar",          77.584, 12.922, 330),
    ("Koramangala",        77.628, 12.935, 320),
    ("Marathahalli",       77.698, 12.952, 410),
    ("Bellandur / Sarjapur", 77.680, 12.915, 370),
    ("BTM Layout",         77.610, 12.912, 360),
    ("Bommanahalli / HSR", 77.640, 12.890, 430),
    ("Electronic City",    77.665, 12.848, 350),
]


def build_voronoi_zones(bounds) -> gpd.GeoDataFrame:
    """Partition the exact AOI rectangle into 24 non-overlapping Voronoi zones."""
    minx, miny, maxx, maxy = bounds
    aoi_poly = Polygon([(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)])
    pts = gpd.GeoSeries([Point(lon, lat) for _, lon, lat, _ in BENGALURU_ZONES], crs=WGS_CRS)
    multi_pt = pts.union_all()
    vor = voronoi_diagram(multi_pt, envelope=aoi_poly.buffer(0.05))

    cells = []
    for name, lon, lat, pop_k in BENGALURU_ZONES:
        pt = Point(lon, lat)
        matched = None
        for poly in vor.geoms:
            if poly.contains(pt):
                matched = poly.intersection(aoi_poly)
                break
        if matched is None or matched.is_empty:
            continue
        cells.append({
            "ward_name": name,
            "population": int(pop_k * 1000),
            "geometry": matched,
        })

    gdf = gpd.GeoDataFrame(cells, crs=WGS_CRS)
    return gdf


def main():
    with rasterio.open(TIF_PATH) as src:
        ndvi = np.nan_to_num(src.read(11).astype(np.float32), nan=0.0)
        b8 = np.nan_to_num(src.read(7).astype(np.float32), nan=0.0)
        b11 = np.nan_to_num(src.read(9).astype(np.float32), nan=0.0)
        transform = src.transform
        bounds = src.bounds

    ndbi = (b11 - b8) / (b11 + b8 + 1e-9)
    gdf_wgs = build_voronoi_zones(bounds)
    gdf_utm = gdf_wgs.to_crs(UTM_CRS)

    # Extract dense parks / canopy patches >= 1.0 ha for walkability & 300m rule
    canopy_mask = (ndvi > 0.35).astype(np.uint8)
    park_geoms = []
    for geom, val in shapes(canopy_mask, mask=(canopy_mask == 1), transform=transform):
        if val != 1 or len(geom["coordinates"][0]) < 8:
            continue
        s = shape(geom)
        if s.area >= 7.0e-7:  # pre-filter (~0.85 ha)
            park_geoms.append(s)

    parks_utm = gpd.GeoDataFrame(geometry=park_geoms, crs=WGS_CRS).to_crs(UTM_CRS)
    parks_utm = parks_utm[parks_utm.geometry.area >= 10000.0].copy()  # >= 1 ha
    parks_utm["geometry"] = parks_utm["geometry"].simplify(15.0, preserve_topology=True)
    park_list = list(parks_utm.geometry)
    park_tree = STRtree(park_list) if park_list else None

    h_img, w_img = ndvi.shape
    rows = []
    for idx, (row_wgs, row_utm) in enumerate(zip(gdf_wgs.itertuples(), gdf_utm.itertuples())):
        geom_wgs = row_wgs.geometry
        geom_utm = row_utm.geometry

        minx, miny, maxx, maxy = geom_wgs.bounds
        r_top, c_left = rasterio.transform.rowcol(transform, minx, maxy)
        r_bot, c_right = rasterio.transform.rowcol(transform, maxx, miny)
        r0 = max(0, min(r_top, r_bot) - 1)
        r1 = min(h_img, max(r_top, r_bot) + 2)
        c0 = max(0, min(c_left, c_right) - 1)
        c1 = min(w_img, max(c_left, c_right) + 2)
        win_shape = (r1 - r0, c1 - c0)
        win_tf = transform * rasterio.Affine.translation(c0, r0)

        inside = rasterize([(geom_wgs, 1)], out_shape=win_shape, transform=win_tf, fill=0, dtype=np.uint8) == 1
        w_ndvi = ndvi[r0:r1, c0:c1][inside]
        w_ndbi = ndbi[r0:r1, c0:c1][inside]
        if w_ndvi.size == 0:
            continue

        area_ha = float(geom_utm.area) / 10000.0
        green_pct = float((w_ndvi > 0.30).mean() * 100.0)
        dense_canopy_pct = float((w_ndvi > 0.40).mean() * 100.0)
        green_m2 = (area_ha * 10000.0) * (green_pct / 100.0)
        dense_m2 = (area_ha * 10000.0) * (dense_canopy_pct / 100.0)
        m2_per_capita = green_m2 / max(row_wgs.population, 1)
        dense_m2_per_capita = dense_m2 / max(row_wgs.population, 1)
        mean_ndvi = float(w_ndvi.mean())
        mean_ndbi = float(w_ndbi.mean())

        # Sample a grid of points inside the ward to estimate 300m park proximity & mean distance
        min_ux, min_uy, max_ux, max_uy = geom_utm.bounds
        xs = np.linspace(min_ux, max_ux, 10)
        ys = np.linspace(min_uy, max_uy, 10)
        sample_pts = [Point(x, y) for x in xs for y in ys if geom_utm.contains(Point(x, y))]
        if not sample_pts:
            sample_pts = [geom_utm.centroid]

        dists = []
        if park_tree is not None:
            for pt in sample_pts:
                nearest_idx = park_tree.nearest(pt)
                d = float(pt.distance(park_list[int(nearest_idx)]))
                dists.append(d)
        mean_park_dist_m = float(np.mean(dists)) if dists else 9999.0
        within_300m_pct = float(np.mean([d <= 300.0 for d in dists]) * 100.0) if dists else 0.0

        # 3-30-300 index (proxy: >=30% canopy & <=300m access)
        score_30 = min(1.0, dense_canopy_pct / 30.0)
        score_300 = within_300m_pct / 100.0
        equity_score = round((0.5 * score_30 + 0.5 * score_300) * 100.0, 1)

        rows.append({
            "ward_name": row_wgs.ward_name,
            "population": int(row_wgs.population),
            "area_ha": round(area_ha, 1),
            "green_cover_pct": round(green_pct, 1),
            "dense_canopy_pct": round(dense_canopy_pct, 1),
            "green_m2_per_capita": round(m2_per_capita, 2),
            "dense_m2_per_capita": round(dense_m2_per_capita, 2),
            "who_compliant": dense_m2_per_capita >= WHO_TARGET_M2_PER_CAPITA,
            "mean_park_dist_m": round(mean_park_dist_m, 0),
            "within_300m_pct": round(within_300m_pct, 1),
            "equity_3_30_300_score": equity_score,
            "mean_ndvi": round(mean_ndvi, 4),
            "mean_ndbi": round(mean_ndbi, 4),
        })

    df = pd.DataFrame(rows).sort_values("green_m2_per_capita", ascending=False).reset_index(drop=True)
    df["equity_rank"] = range(1, len(df) + 1)
    df.to_csv(OUT_CSV, index=False)

    merged = gdf_wgs[["ward_name", "geometry"]].merge(df, on="ward_name")
    merged.to_file(OUT_GEOJSON, driver="GeoJSON")
    print(f"[INFO] 24-zone green equity saved -> {OUT_CSV} ({len(df)} zones)")
    print(f"[INFO] WHO >=9 m2/capita compliant: {int(df['who_compliant'].sum())}/{len(df)} zones")


if __name__ == "__main__":
    main()
