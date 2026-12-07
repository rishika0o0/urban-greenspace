"""
16_lakes_and_connectivity.py
----------------------------
Extracts two ecological intelligence layers directly from the 10 m Sentinel-2
composite GeoTIFF (data/bengaluru_s2_ndvi_composite_feb_apr_2024.tif):

1. Lake Health & Riparian Buffer Monitor
   - Detects open-water bodies (MNDWI > 0.0 & NDVI < 0.20), vectorises them
     in EPSG:32643 (UTM 43N), filters >= 3.0 ha, and matches known Bengaluru lakes.
   - Measures in-lake Chlorophyll/Algal proxy NDCI = (B5 - B4)/(B5 + B4) and MNDWI.
   - Samples 100 m and 300 m riparian buffer rings around each lake to quantify
     green-buffer preservation (NDVI > 0.25) vs impervious encroachment (NDBI > 0.05).

2. Urban Canopy Ecological Connectivity & Corridor Gap Analysis (NetworkX)
   - Vectorises dense canopy patches (NDVI > 0.35, >= 2.0 ha) in EPSG:32643.
   - Builds a spatial connectivity graph (edges <= 500 m edge-to-edge distance)
     and computes Largest Patch Index, Effective Mesh Size, Connected Components,
     betweenness-centrality bridge patches, and top priority corridor gaps
     between disconnected canopy clusters.

Outputs:
  data/lake_health.csv
  data/lakes.geojson
  data/ecology_summary.json
  data/canopy_patches.geojson
  data/corridor_gaps.geojson

Usage:
  python 16_lakes_and_connectivity.py
"""

import json
import os
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes, rasterize
from shapely.geometry import LineString, shape
from shapely.ops import nearest_points
from shapely.strtree import STRtree

TIF_PATH = os.path.join("data", "bengaluru_s2_ndvi_composite_feb_apr_2024.tif")
LAKE_CSV = os.path.join("data", "lake_health.csv")
LAKE_GEOJSON = os.path.join("data", "lakes.geojson")
ECOLOGY_JSON = os.path.join("data", "ecology_summary.json")
PATCH_GEOJSON = os.path.join("data", "canopy_patches.geojson")
GAP_GEOJSON = os.path.join("data", "corridor_gaps.geojson")

UTM_CRS = "EPSG:32643"   # UTM Zone 43N (Bengaluru, metres)
WGS_CRS = "EPSG:4326"
EPS = 1e-9

# Known Bengaluru lakes (name -> (lon, lat)) for proximity matching
KNOWN_LAKES = {
    "Bellandur Lake": (77.670, 12.936),
    "Varthur Lake": (77.742, 12.944),
    "Hebbal Lake": (77.586, 13.046),
    "Nagavara Lake": (77.611, 13.043),
    "Ulsoor Lake": (77.620, 12.982),
    "Sankey Tank": (77.573, 13.010),
    "Madivala Lake": (77.619, 12.905),
    "Agara Lake": (77.641, 12.922),
    "Yelahanka Lake": (77.590, 13.106),
    "Jakkur Lake": (77.615, 13.081),
    "Rachenahalli Lake": (77.624, 13.063),
    "Puttenahalli Lake": (77.588, 12.890),
    "Kaikondrahalli Lake": (77.678, 12.913),
    "Doddanekundi Lake": (77.694, 12.976),
    "Kalkere Lake": (77.675, 13.027),
    "Kempambudhi Lake": (77.562, 12.947),
    "Lalbagh Lake": (77.585, 12.947),
    "Hesaraghatta / Byramangala": (77.488, 13.138),
    "Begur Lake": (77.630, 12.877),
    "Hulimavu Lake": (77.598, 12.874),
    "Byrasandra Lake": (77.595, 12.938),
    "BTM / Madiwala East": (77.610, 12.909),
    "Vengaiahnakere Lake": (77.688, 13.005),
    "Allalasandra Lake": (77.582, 13.091),
    "Dorekere Lake": (77.547, 12.899),
}


def match_lake_name(lon: float, lat: float, used: set, idx: int) -> str:
    best_name, best_dist = None, 1e9
    for name, (klon, klat) in KNOWN_LAKES.items():
        if name in used:
            continue
        d = ((lon - klon) ** 2 + (lat - klat) ** 2) ** 0.5
        if d < best_dist:
            best_dist = d
            best_name = name
    if best_name and best_dist < 0.022:  # ~2.4 km match tolerance
        used.add(best_name)
        return best_name
    return f"Bengaluru Lake #{idx:02d}"


def vectorise_mask(binary_mask: np.ndarray, transform, min_deg2: float = 1e-6) -> gpd.GeoDataFrame:
    geoms = []
    for geom, val in shapes(binary_mask.astype(np.uint8), mask=(binary_mask == 1), transform=transform):
        if val != 1:
            continue
        if len(geom["coordinates"][0]) < 12:
            continue
        s = shape(geom)
        # Fast degree-area pre-filter (at 13 deg N, 1 ha ~ 8.3e-7 deg^2)
        if s.area >= min_deg2:
            geoms.append(s)
    if not geoms:
        return gpd.GeoDataFrame(geometry=[], crs=WGS_CRS)
    gdf = gpd.GeoDataFrame(geometry=geoms, crs=WGS_CRS).to_crs(UTM_CRS)
    gdf["geometry"] = gdf["geometry"].apply(lambda g: g if g.is_valid else g.buffer(0))
    gdf["area_m2"] = gdf.geometry.area
    gdf["area_ha"] = gdf["area_m2"] / 10000.0
    gdf["geometry"] = gdf["geometry"].simplify(10.0, preserve_topology=True)
    return gdf


def analyze_lakes(b3, b4, b5, b8, b11, ndvi, transform):
    mndwi = (b3 - b11) / (b3 + b11 + EPS)
    ndbi = (b11 - b8) / (b11 + b8 + EPS)
    ndci = (b5 - b4) / (b5 + b4 + EPS)

    water_mask = ((mndwi > 0.0) & (ndvi < 0.20)).astype(np.uint8)
    gdf_utm = vectorise_mask(water_mask, transform, min_deg2=2.0e-6)
    gdf_utm = gdf_utm[gdf_utm["area_ha"] >= 3.0].sort_values("area_ha", ascending=False).reset_index(drop=True)

    gdf_wgs = gdf_utm.to_crs(WGS_CRS)
    used_names = set()
    rows = []
    lake_geoms_wgs = []

    h_img, w_img = ndvi.shape
    for idx, (row_utm, row_wgs) in enumerate(zip(gdf_utm.itertuples(), gdf_wgs.itertuples()), start=1):
        geom_utm = row_utm.geometry
        geom_wgs = row_wgs.geometry
        c_wgs = geom_wgs.centroid
        name = match_lake_name(c_wgs.x, c_wgs.y, used_names, idx)

        buf100_wgs = gpd.GeoSeries([geom_utm.buffer(100).difference(geom_utm)], crs=UTM_CRS).to_crs(WGS_CRS).iloc[0]
        buf300_wgs = gpd.GeoSeries([geom_utm.buffer(300).difference(geom_utm)], crs=UTM_CRS).to_crs(WGS_CRS).iloc[0]

        # Windowed rasterization over the 300m buffer bounding box (fast!)
        minx, miny, maxx, maxy = buf300_wgs.bounds
        r_top, c_left = rasterio.transform.rowcol(transform, minx, maxy)
        r_bot, c_right = rasterio.transform.rowcol(transform, maxx, miny)
        r0 = max(0, min(r_top, r_bot) - 2)
        r1 = min(h_img, max(r_top, r_bot) + 3)
        c0 = max(0, min(c_left, c_right) - 2)
        c1 = min(w_img, max(c_left, c_right) + 3)
        win_shape = (r1 - r0, c1 - c0)
        win_tf = transform * rasterio.Affine.translation(c0, r0)

        in_lake = rasterize([(geom_wgs, 1)], out_shape=win_shape, transform=win_tf, fill=0, dtype=np.uint8) == 1
        in_100 = rasterize([(buf100_wgs, 1)], out_shape=win_shape, transform=win_tf, fill=0, dtype=np.uint8) == 1
        in_300 = rasterize([(buf300_wgs, 1)], out_shape=win_shape, transform=win_tf, fill=0, dtype=np.uint8) == 1

        w_ndci = ndci[r0:r1, c0:c1]
        w_mndwi = mndwi[r0:r1, c0:c1]
        w_ndvi = ndvi[r0:r1, c0:c1]
        w_ndbi = ndbi[r0:r1, c0:c1]

        mean_ndci = float(np.nanmean(w_ndci[in_lake])) if in_lake.any() else 0.0
        mean_mndwi = float(np.nanmean(w_mndwi[in_lake])) if in_lake.any() else 0.0
        buf100_green = float(np.nanmean(w_ndvi[in_100] > 0.25) * 100.0) if in_100.any() else 0.0
        buf100_urban = float(np.nanmean(w_ndbi[in_100] > 0.05) * 100.0) if in_100.any() else 0.0
        buf300_green = float(np.nanmean(w_ndvi[in_300] > 0.25) * 100.0) if in_300.any() else 0.0

        if mean_ndci > 0.12:
            algal_risk = "High"
        elif mean_ndci > 0.04:
            algal_risk = "Moderate"
        else:
            algal_risk = "Low"

        rows.append({
            "lake_name": name,
            "area_ha": round(float(row_utm.area_ha), 2),
            "centroid_lon": round(float(c_wgs.x), 5),
            "centroid_lat": round(float(c_wgs.y), 5),
            "mean_mndwi": round(mean_mndwi, 4),
            "mean_ndci": round(mean_ndci, 4),
            "algal_risk": algal_risk,
            "buffer_100m_green_pct": round(buf100_green, 1),
            "buffer_100m_urban_pct": round(buf100_urban, 1),
            "buffer_300m_green_pct": round(buf300_green, 1),
        })
        lake_geoms_wgs.append(geom_wgs)

    lake_df = pd.DataFrame(rows)
    lake_df.to_csv(LAKE_CSV, index=False)

    lake_gdf = gpd.GeoDataFrame(lake_df, geometry=lake_geoms_wgs, crs=WGS_CRS)
    lake_gdf.to_file(LAKE_GEOJSON, driver="GeoJSON")
    print(f"[INFO] Lakes detected (>=3 ha): {len(lake_df)} -> {LAKE_CSV}")
    return lake_df


def analyze_connectivity(ndvi, transform):
    canopy_mask = (ndvi > 0.35).astype(np.uint8)
    gdf_utm = vectorise_mask(canopy_mask, transform, min_deg2=1.4e-6)
    gdf_utm = gdf_utm[gdf_utm["area_ha"] >= 2.0].sort_values("area_ha", ascending=False).reset_index(drop=True)
    gdf_utm["patch_id"] = [f"P{i:04d}" for i in range(len(gdf_utm))]
    gdf_utm["perimeter_m"] = gdf_utm.geometry.length
    gdf_utm["shape_index"] = gdf_utm["perimeter_m"] / (2.0 * np.sqrt(np.pi * gdf_utm["area_m2"]) + EPS)

    total_aoi_m2 = float(ndvi.shape[0] * ndvi.shape[1] * 100.0)  # ~100 m^2 per 10m pixel
    total_canopy_ha = float(gdf_utm["area_ha"].sum())
    lpi_pct = float(gdf_utm["area_m2"].max() / total_aoi_m2 * 100.0) if len(gdf_utm) else 0.0
    eff_mesh_ha = float(((gdf_utm["area_m2"] ** 2).sum() / total_aoi_m2) / 10000.0) if len(gdf_utm) else 0.0

    # Build Spatial Graph with 500 m ecological dispersal threshold
    geoms = list(gdf_utm.geometry)
    tree = STRtree(geoms)
    G = nx.Graph()
    for idx, row in gdf_utm.iterrows():
        G.add_node(idx, patch_id=row["patch_id"], area_ha=float(row["area_ha"]))

    nn_dists = []
    for i, geom in enumerate(geoms):
        candidates = tree.query(geom.buffer(500.0))
        min_d = None
        for j in candidates:
            j = int(j)
            if j <= i:
                continue
            d = float(geom.distance(geoms[j]))
            if d <= 500.0:
                G.add_edge(i, j, distance_m=round(d, 1))
                min_d = d if min_d is None else min(min_d, d)
        if min_d is not None:
            nn_dists.append(min_d)

    components = list(nx.connected_components(G))
    comp_id_map = {}
    for cid, comp in enumerate(sorted(components, key=lambda c: sum(G.nodes[n]["area_ha"] for n in c), reverse=True)):
        for n in comp:
            comp_id_map[n] = cid

    betw = nx.betweenness_centrality(G, k=min(80, max(1, len(G)))) if G.number_of_edges() > 0 else {n: 0.0 for n in G.nodes}
    gdf_utm["component_id"] = [comp_id_map[i] for i in range(len(gdf_utm))]
    gdf_utm["degree"] = [G.degree(i) for i in range(len(gdf_utm))]
    gdf_utm["bridge_score"] = [round(float(betw[i]), 4) for i in range(len(gdf_utm))]

    # Identify top corridor gaps between top 20 largest disconnected components using STRtree
    top_comps = sorted(components, key=lambda c: sum(G.nodes[n]["area_ha"] for n in c), reverse=True)[:20]
    gap_rows = []
    gap_lines_utm = []
    comp_rep_nodes = [sorted(c, key=lambda n: G.nodes[n]["area_ha"], reverse=True)[:5] for c in top_comps]
    for a in range(len(top_comps)):
        for b in range(a + 1, len(top_comps)):
            best_pair = None
            best_d = 1e9
            for u in comp_rep_nodes[a]:
                for v in comp_rep_nodes[b]:
                    d = float(geoms[u].distance(geoms[v]))
                    if d < best_d:
                        best_d = d
                        best_pair = (u, v)
            if best_pair and 500.0 < best_d <= 2500.0:
                u, v = best_pair
                p1, p2 = nearest_points(geoms[u], geoms[v])
                area_a = sum(G.nodes[n]["area_ha"] for n in top_comps[a])
                area_b = sum(G.nodes[n]["area_ha"] for n in top_comps[b])
                priority = (area_a + area_b) / max(best_d, 100.0)
                gap_rows.append({
                    "from_patch": gdf_utm.loc[u, "patch_id"],
                    "to_patch": gdf_utm.loc[v, "patch_id"],
                    "gap_distance_m": round(best_d, 1),
                    "combined_cluster_ha": round(area_a + area_b, 1),
                    "corridor_priority": round(priority, 3),
                })
                gap_lines_utm.append(LineString([p1, p2]))

    if gap_rows:
        gap_gdf = gpd.GeoDataFrame(gap_rows, geometry=gap_lines_utm, crs=UTM_CRS).to_crs(WGS_CRS)
        gap_gdf = gap_gdf.sort_values("corridor_priority", ascending=False).head(15).reset_index(drop=True)
    else:
        gap_gdf = gpd.GeoDataFrame(columns=["from_patch", "to_patch", "gap_distance_m", "combined_cluster_ha", "corridor_priority"], geometry=[], crs=WGS_CRS)
    gap_gdf.to_file(GAP_GEOJSON, driver="GeoJSON")

    # Export top 250 largest patches to keep GeoJSON lightweight for Folium
    patch_export = gdf_utm.head(250).to_crs(WGS_CRS)
    patch_export["geometry"] = patch_export["geometry"].simplify(0.0001)
    patch_export[["patch_id", "area_ha", "shape_index", "component_id", "degree", "bridge_score", "geometry"]].to_file(
        PATCH_GEOJSON, driver="GeoJSON"
    )

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    max_edges = max(n_nodes * (n_nodes - 1) / 2, 1)
    summary = {
        "total_patches_ge_2ha": int(n_nodes),
        "total_patch_canopy_ha": round(total_canopy_ha, 1),
        "connected_components": int(len(components)),
        "corridor_links_500m": int(n_edges),
        "largest_patch_index_pct": round(lpi_pct, 2),
        "effective_mesh_size_ha": round(eff_mesh_ha, 2),
        "mean_nearest_link_m": round(float(np.mean(nn_dists)) if nn_dists else 0.0, 1),
        "gamma_connectivity": round(float(n_edges / max_edges), 5),
        "top_bridge_patches": gdf_utm.sort_values("bridge_score", ascending=False).head(5)[
            ["patch_id", "area_ha", "degree", "bridge_score"]
        ].to_dict("records"),
    }
    with open(ECOLOGY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] Canopy patches (>=2 ha): {n_nodes} | Components: {len(components)} | Corridor links: {n_edges}")
    return summary


def main():
    with rasterio.open(TIF_PATH) as src:
        # Bands 1-indexed: 2:B3, 3:B4, 4:B5, 7:B8, 9:B11, 11:NDVI
        b3 = np.nan_to_num(src.read(2).astype(np.float32), nan=0.0)
        b4 = np.nan_to_num(src.read(3).astype(np.float32), nan=0.0)
        b5 = np.nan_to_num(src.read(4).astype(np.float32), nan=0.0)
        b8 = np.nan_to_num(src.read(7).astype(np.float32), nan=0.0)
        b11 = np.nan_to_num(src.read(9).astype(np.float32), nan=0.0)
        ndvi = np.nan_to_num(src.read(11).astype(np.float32), nan=0.0)
        transform = src.transform

    analyze_lakes(b3, b4, b5, b8, b11, ndvi, transform)
    analyze_connectivity(ndvi, transform)


if __name__ == "__main__":
    main()
