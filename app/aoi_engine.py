"""
app/aoi_engine.py
-----------------
Sub-tile (10 m resolution) Custom AOI clipping, live on-demand ResNet-18 +
5-class U-Net + Grad-CAM inference centered on any drawn polygon or landmark,
and vectorised GeoJSON canopy export directly from the Sentinel-2 GeoTIFF.
"""

import json
import os
import numpy as np
import torch
import torch.nn.functional as F
import rasterio
from rasterio.features import shapes
from rasterio.mask import mask as rio_mask
from rasterio.windows import from_bounds
import geopandas as gpd
from shapely.geometry import box, mapping, shape

UTM_CRS = "EPSG:32643"
WGS_CRS = "EPSG:4326"
EPS = 1e-9

MC_CLASS_NAMES = ["Built-up", "Dense Canopy", "Sparse Veg", "Water", "Bare Soil"]
MC_PALETTE = np.array([
    [100, 116, 139],
    [22,  163, 74],
    [134, 239, 172],
    [2,   132, 199],
    [217, 119, 6],
], dtype=np.float32)

# Iconic Bengaluru landmarks inside [77.45, 77.75] x [12.83, 13.14]
# (min_lon, min_lat, max_lon, max_lat)
BENGALURU_LANDMARKS = {
    "Cubbon Park": (77.586, 12.971, 77.601, 12.982),
    "Lalbagh Botanical Garden": (77.579, 12.944, 77.593, 12.956),
    "IISc Bengaluru Campus": (77.560, 13.013, 77.575, 13.028),
    "Bellandur Lake & Buffer": (77.648, 12.922, 77.688, 12.947),
    "Hebbal Lake & Flyover": (77.578, 13.038, 77.597, 13.053),
    "Sankey Tank & Malleshwaram": (77.568, 13.004, 77.579, 13.015),
    "Ulsoor Lake": (77.613, 12.975, 77.628, 12.988),
    "Koramangala 4th Block": (77.618, 12.926, 77.638, 12.942),
}

# Offline locality geocoder inside Greater Bengaluru AOI (lon, lat)
BENGALURU_LOCALITIES = {
    "indiranagar": (77.6408, 12.9784),
    "whitefield": (77.7499, 12.9698),
    "koramangala": (77.6271, 12.9352),
    "hsr layout": (77.6389, 12.9121),
    "jayanagar": (77.5838, 12.9308),
    "jp nagar": (77.5857, 12.9063),
    "electronic city": (77.6770, 12.8452),
    "hebbal": (77.5970, 13.0354),
    "yelahanka": (77.5963, 13.1007),
    "malleshwaram": (77.5704, 13.0055),
    "rajajinagar": (77.5526, 12.9982),
    "basavanagudi": (77.5738, 12.9406),
    "banashankari": (77.5568, 12.9255),
    "marathahalli": (77.7010, 12.9592),
    "bellandur": (77.6762, 12.9260),
    "sarjapur": (77.6844, 12.9094),
    "kr puram": (77.6955, 13.0105),
    "mahadevapura": (77.6996, 12.9912),
    "btm layout": (77.6101, 12.9166),
    "vijayanagar": (77.5356, 12.9707),
    "yeshwanthpur": (77.5413, 13.0250),
    "dasarahalli": (77.5150, 13.0460),
    "kengeri": (77.4820, 12.9177),
    "shivajinagar": (77.6046, 12.9857),
    "cubbon park": (77.5929, 12.9763),
    "lalbagh": (77.5848, 12.9507),
}


def geocode_locality(query: str):
    """Resolve a Bengaluru locality query to (matched_name, lon, lat, bbox) offline-first."""
    q = (query or "").strip().lower()
    if not q:
        return None
    for name, (lon, lat) in BENGALURU_LOCALITIES.items():
        if q in name or name in q:
            delta = 0.012
            return name.title(), lon, lat, (lon - delta, lat - delta, lon + delta, lat + delta)
    # Optional online Nominatim fallback when network is permitted
    try:
        import requests
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": f"{query}, Bengaluru, India", "format": "json", "limit": 1},
            headers={"User-Agent": "CanopyIntelligence/1.0"},
            timeout=3,
        )
        if resp.ok and resp.json():
            hit = resp.json()[0]
            lon, lat = float(hit["lon"]), float(hit["lat"])
            delta = 0.012
            return hit.get("display_name", query).split(",")[0], lon, lat, (lon - delta, lat - delta, lon + delta, lat + delta)
    except Exception:
        pass
    return None


def load_uploaded_chip(uploaded_bytes: bytes, filename: str):
    """Load an uploaded .npy or .tif Sentinel-2 chip into an (11, 256, 256) float32 array."""
    import io
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".npy":
        arr = np.load(io.BytesIO(uploaded_bytes)).astype(np.float32)
    elif ext in (".tif", ".tiff"):
        with rasterio.MemoryFile(uploaded_bytes) as mem:
            with mem.open() as src:
                arr = src.read().astype(np.float32)
    else:
        raise ValueError("Unsupported file type. Upload a .tif/.tiff or .npy chip.")

    if arr.ndim == 2:
        raise ValueError("Expected multi-band array (10 or 11 channels, H, W).")
    if arr.shape[0] == 10:
        # Derive NDVI = (B8 - B4) / (B8 + B4) if only 10 raw bands were provided
        b8, b4 = arr[6], arr[2]
        ndvi = (b8 - b4) / (b8 + b4 + EPS)
        arr = np.concatenate([arr, ndvi[None]], axis=0)
    if arr.shape[0] < 11:
        raise ValueError(f"Expected 10 or 11 bands, got {arr.shape[0]}.")
    arr = arr[:11]
    if arr.shape[1:] != (256, 256):
        # Center-crop or resize to 256x256 using torch bilinear interpolation
        t = torch.tensor(np.nan_to_num(arr, nan=0.0)[None], dtype=torch.float32)
        t = F.interpolate(t, size=(256, 256), mode="bilinear", align_corners=False)
        arr = t[0].numpy()
    return np.nan_to_num(arr, nan=0.0)


def landmark_geojson(name: str) -> dict:
    """Return a GeoJSON Feature dict for a named landmark bounding box."""
    bbox = BENGALURU_LANDMARKS[name]
    return {
        "type": "Feature",
        "properties": {"name": name},
        "geometry": mapping(box(*bbox)),
    }


def make_rgb_uint8(chip: np.ndarray) -> np.ndarray:
    """Stretch B4/B3/B2 of an (11, H, W) chip to uint8 RGB."""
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


def clip_aoi_pixels(polygons: list, tif_path: str) -> dict:
    """Clip the 10 m 11-band GeoTIFF by shapely polygons and compute exact metrics.

    Returns dict with area_ha, pixel_count, spectral means, 5-class spectral
    breakdown, clipped RGB/NDVI crop, and vectorised canopy GeoJSON string.
    """
    if not polygons or not os.path.exists(tif_path):
        return {}

    gdf_poly = gpd.GeoDataFrame(geometry=polygons, crs=WGS_CRS)
    union_geom = gdf_poly.union_all()
    if union_geom.is_empty:
        return {}

    area_m2 = float(gpd.GeoSeries([union_geom], crs=WGS_CRS).to_crs(UTM_CRS).area.iloc[0])
    area_ha = area_m2 / 10000.0

    with rasterio.open(tif_path) as src:
        tif_box = box(*src.bounds)
        clipped_geom = union_geom.intersection(tif_box)
        if clipped_geom.is_empty:
            return {"outside_bounds": True}

        out_img, out_transform = rio_mask(src, [mapping(clipped_geom)], crop=True, filled=False)

    # out_img is a masked array of shape (11, H, W)
    valid_mask = ~np.ma.getmaskarray(out_img[10]) & np.isfinite(out_img.data[10])
    n_px = int(valid_mask.sum())
    if n_px == 0:
        return {"outside_bounds": True}

    data = np.nan_to_num(out_img.data.astype(np.float32), nan=0.0)
    b2, b3, b4, b8, b11, ndvi = data[0], data[1], data[2], data[6], data[8], data[10]

    mndwi = (b3 - b11) / (b3 + b11 + EPS)
    ndwi = (b3 - b8) / (b3 + b8 + EPS)
    ndbi = (b11 - b8) / (b11 + b8 + EPS)
    bsi = ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2) + EPS)

    # 5-class pixel classification inside polygon
    cls_map = np.zeros(ndvi.shape, dtype=np.uint8)
    water = (mndwi > 0.0) & (ndvi < 0.20)
    dense = (~water) & (ndvi > 0.40)
    sparse = (~water) & (~dense) & (ndvi > 0.22)
    bare = (~water) & (~dense) & (~sparse) & (bsi > 0.14) & (ndbi < 0.14)
    cls_map[dense] = 1
    cls_map[sparse] = 2
    cls_map[water] = 3
    cls_map[bare] = 4

    v_ndvi = ndvi[valid_mask]
    v_ndbi = ndbi[valid_mask]
    v_ndwi = ndwi[valid_mask]
    v_mndwi = mndwi[valid_mask]
    v_cls = cls_map[valid_mask]

    mean_ndvi = float(v_ndvi.mean())
    mean_ndbi = float(v_ndbi.mean())
    mean_ndwi = float(v_ndwi.mean())
    mean_mndwi = float(v_mndwi.mean())

    # Prefer REAL Landsat 8/9 ST_B10 LST GeoTIFF if present alongside Sentinel-2 TIF
    lst_tif = os.path.join(os.path.dirname(tif_path), "bengaluru_landsat_lst_2024.tif")
    lst_source = "spectral_proxy"
    lst_est_c = 28.0 + mean_ndbi * 8.0 - mean_ndvi * 6.0
    if os.path.exists(lst_tif):
        try:
            with rasterio.open(lst_tif) as lsrc:
                l_clip = clipped_geom.intersection(box(*lsrc.bounds))
                if not l_clip.is_empty:
                    l_img, _ = rio_mask(lsrc, [mapping(l_clip)], crop=True, filled=False)
                    l_valid = ~np.ma.getmaskarray(l_img[0]) & np.isfinite(l_img.data[0])
                    if l_valid.any():
                        lst_est_c = float(l_img.data[0][l_valid].mean())
                        lst_source = "landsat_8_9_st_b10"
        except Exception:
            pass

    green_px = int((v_ndvi > 0.30).sum())
    green_pct = green_px / n_px * 100.0
    green_ha = area_ha * (green_pct / 100.0)

    class_breakdown = []
    for idx, cname in enumerate(MC_CLASS_NAMES):
        cnt = int((v_cls == idx).sum())
        pct = cnt / n_px * 100.0
        class_breakdown.append({
            "Class": cname,
            "Pixels": cnt,
            "Share (%)": round(pct, 1),
            "Est. Area (ha)": round(area_ha * pct / 100.0, 2),
        })

    # Vectorise green canopy (NDVI > 0.30) inside the AOI to GeoJSON
    canopy_bin = ((ndvi > 0.30) & valid_mask).astype(np.uint8)
    canopy_geoms = [
        {"type": "Feature", "properties": {"class": "green_canopy"}, "geometry": geom}
        for geom, val in shapes(canopy_bin, mask=(canopy_bin == 1), transform=out_transform)
        if val == 1
    ]
    canopy_geojson = json.dumps({"type": "FeatureCollection", "features": canopy_geoms})

    centroid = clipped_geom.centroid
    return {
        "outside_bounds": False,
        "area_ha": area_ha,
        "area_km2": area_ha / 100.0,
        "pixel_count": n_px,
        "green_pct": green_pct,
        "green_ha": green_ha,
        "mean_ndvi": mean_ndvi,
        "mean_ndbi": mean_ndbi,
        "mean_ndwi": mean_ndwi,
        "mean_mndwi": mean_mndwi,
        "lst_est_c": lst_est_c,
        "lst_source": lst_source,
        "class_breakdown": class_breakdown,
        "canopy_geojson": canopy_geojson,
        "canopy_polygon_count": len(canopy_geoms),
        "centroid_lon": float(centroid.x),
        "centroid_lat": float(centroid.y),
    }


def extract_centered_chip(tif_path: str, lon: float, lat: float, size: int = 256):
    """Extract an (11, size, size) chip centered on (lon, lat) from the GeoTIFF."""
    if not os.path.exists(tif_path):
        return None
    with rasterio.open(tif_path) as src:
        row, col = src.index(lon, lat)
        half = size // 2
        r0 = max(0, min(src.height - size, row - half))
        c0 = max(0, min(src.width - size, col - half))
        window = rasterio.windows.Window(c0, r0, size, size)
        chip = src.read(window=window).astype(np.float32)
        if chip.shape != (11, size, size):
            return None
        return np.nan_to_num(chip, nan=0.0)


def run_live_chip_inference(
    chip_raw: np.ndarray,
    resnet_model,
    resnet_stats: dict,
    compute_gradcam_fn,
    mc_unet_model=None,
    mc_stats: dict = None,
) -> dict:
    """Run live ResNet-18 + Grad-CAM + optional 5-class 10-band U-Net on a 256x256 chip."""
    rgb = make_rgb_uint8(chip_raw)
    out = {"rgb": rgb}

    if resnet_model is not None and resnet_stats is not None:
        mean = np.asarray(resnet_stats["mean"], dtype=np.float32)[:, None, None]
        std = np.asarray(resnet_stats["std"], dtype=np.float32)[:, None, None]
        chip_norm = (chip_raw - mean) / std
        x = torch.tensor(chip_norm[None], dtype=torch.float32)
        with torch.no_grad():
            logits = resnet_model(x)
            probs = F.softmax(logits, dim=1)[0]
        pred = int(logits[0].argmax())
        conf = float(probs[pred])
        cam = compute_gradcam_fn(resnet_model, chip_norm, pred)
        out["resnet_pred"] = "green" if pred == 1 else "non_green"
        out["resnet_conf"] = conf
        out["gradcam"] = cam

    if mc_unet_model is not None and mc_stats is not None:
        mean10 = np.asarray(mc_stats["mean"], dtype=np.float32)[:, None, None]
        std10 = np.asarray(mc_stats["std"], dtype=np.float32)[:, None, None]
        chip_10 = (chip_raw[:10] - mean10) / std10
        x10 = torch.tensor(chip_10[None], dtype=torch.float32)
        with torch.no_grad():
            pred_mask = mc_unet_model(x10).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        overlay = np.clip(0.5 * rgb.astype(np.float32) + 0.5 * MC_PALETTE[pred_mask], 0, 255).astype(np.uint8)
        counts = np.bincount(pred_mask.ravel(), minlength=5)
        out["mc_overlay"] = overlay
        out["mc_shares"] = {
            MC_CLASS_NAMES[i]: round(float(counts[i] / pred_mask.size * 100.0), 1)
            for i in range(5)
        }

    return out
