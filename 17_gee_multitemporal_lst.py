"""
17_gee_multitemporal_lst.py
---------------------------
Upgraded Google Earth Engine extractor supporting:
  1. Multi-year Sentinel-2 SR harmonized composites (e.g. 2019 vs 2024)
     for true multi-temporal change detection (replacing simulated 2019).
  2. Landsat 8/9 Collection 2 Level-2 thermal Band 10 (ST_B10) Land
     Surface Temperature (Celsius) composite for true UHI correlation.

Usage:
  python 17_gee_multitemporal_lst.py --years 2019 2024 --season-start 02-01 --season-end 04-30
  python 17_gee_multitemporal_lst.py --dry-run

Requires:
  earthengine authenticate
"""

import argparse
import os
import ee

GEE_PROJECT = "my-project-511412"
BENGALURU_BBOX = (77.45, 12.83, 77.75, 13.14)
SPECTRAL_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12", "NDVI"]
DRIVE_FOLDER = "bengaluru_greenspace_gee"


def mask_s2_clouds(image: ee.Image) -> ee.Image:
    scl = image.select("SCL")
    clear = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7)).Or(scl.eq(11))
    return image.updateMask(clear)


def build_s2_composite(aoi: ee.Geometry, start_date: str, end_date: str, max_cloud: float = 10.0) -> ee.Image:
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .map(mask_s2_clouds)
    )
    comp = col.median()
    ndvi = comp.normalizedDifference(["B8", "B4"]).rename("NDVI")
    return comp.addBands(ndvi).select(SPECTRAL_BANDS).toFloat().clip(aoi)


def mask_landsat_l2(image: ee.Image) -> ee.Image:
    qa = image.select("QA_PIXEL")
    # Bit 3 = cloud, Bit 4 = cloud shadow
    clear = qa.bitwiseAnd(1 << 3).eq(0).And(qa.bitwiseAnd(1 << 4).eq(0))
    # Scale ST_B10 to Celsius: DN * 0.00341802 + 149.0 - 273.15
    lst_c = (
        image.select("ST_B10")
        .multiply(0.00341802)
        .add(149.0 - 273.15)
        .rename("LST_C")
    )
    return image.addBands(lst_c).updateMask(clear)


def build_landsat_lst_composite(aoi: ee.Geometry, start_date: str, end_date: str) -> ee.Image:
    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
    l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
    col = (
        l8.merge(l9)
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUD_COVER", 20))
        .map(mask_landsat_l2)
    )
    return col.select("LST_C").median().toFloat().clip(aoi)


def export_to_drive(image: ee.Image, description: str, aoi: ee.Geometry, scale: int) -> None:
    task = ee.batch.Export.image.toDrive(
        image=image,
        description=description,
        folder=DRIVE_FOLDER,
        fileNamePrefix=description,
        region=aoi,
        scale=scale,
        crs="EPSG:4326",
        maxPixels=1e10,
        fileFormat="GeoTIFF",
    )
    task.start()
    print(f"[EXPORT] Started Drive task '{description}' (scale={scale}m)")


def main():
    parser = argparse.ArgumentParser(description="Multi-year Sentinel-2 & Landsat 8/9 LST GEE Exporter")
    parser.add_argument("--years", nargs="+", type=int, default=[2019, 2024])
    parser.add_argument("--season-start", default="02-01", help="MM-DD start")
    parser.add_argument("--season-end", default="04-30", help="MM-DD end")
    parser.add_argument("--project", default=GEE_PROJECT)
    parser.add_argument("--dry-run", action="store_true", help="Print export plan without calling Earth Engine")
    args = parser.parse_args()

    if args.dry_run:
        print(f"[DRY-RUN] AOI={BENGALURU_BBOX}, Project={args.project}")
        for yr in args.years:
            s_dt, e_dt = f"{yr}-{args.season_start}", f"{yr}-{args.season_end}"
            print(f"  -> Sentinel-2 11-band composite ({s_dt}..{e_dt}) @ 10m")
            print(f"  -> Landsat 8/9 ST_B10 LST_C ({s_dt}..{e_dt}) @ 30m")
        return

    creds = os.path.expanduser("~/.config/earthengine/credentials")
    if not os.path.exists(creds):
        ee.Authenticate()
    ee.Initialize(project=args.project)

    aoi = ee.Geometry.Rectangle(list(BENGALURU_BBOX))
    for yr in args.years:
        s_dt = f"{yr}-{args.season_start}"
        e_dt = f"{yr}-{args.season_end}"
        s2_img = build_s2_composite(aoi, s_dt, e_dt)
        lst_img = build_landsat_lst_composite(aoi, s_dt, e_dt)
        export_to_drive(s2_img, f"bengaluru_s2_composite_{yr}", aoi, scale=10)
        export_to_drive(lst_img, f"bengaluru_landsat_lst_{yr}", aoi, scale=30)


if __name__ == "__main__":
    main()
