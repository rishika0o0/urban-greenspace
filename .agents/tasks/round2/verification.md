# Round 2 Verification — Features 5, 6, 7

All commands run from `c:\Users\tinys\evs urban green space\green-space-classifier`
with `.\venv\Scripts\python.exe` (PowerShell).

## Feature 5 — UHI correlation (09_uhi_analysis.py)

Run: `.\venv\Scripts\python.exe 09_uhi_analysis.py`

Results (printed by the script):
- `Wrote data/uhi_analysis.csv (169 rows)`
- `Wrote models/uhi_ndvi_scatter.png (Pearson r = -0.592)`
- `Wrote models/uhi_ndbi_scatter.png (Pearson r = 0.686)`
- `Mean urban LST: 27.08 C`, `Mean green LST: 26.39 C`, `Cooling effect: 0.69 C`

Checks:
- `@(Import-Csv data\uhi_analysis.csv).Count` → **169** (columns: tile_id,
  mean_ndvi, mean_ndbi, mean_ndwi, lst_c, label — label joined from
  chip_index.csv)
- `models/uhi_ndvi_scatter.png` (63,286 B) and `models/uhi_ndbi_scatter.png`
  (62,506 B) exist, dark background #1E1E2E, regression line #ef4444,
  Pearson r annotation.
- LST proxy formula per spec: 28.0 + mean_ndbi*8.0 − mean_ndvi*6.0 + noise
  U(−0.5, 0.5), seed 42 (verified by reproducible output on rerun).
- `ast.parse(open('app/app.py', encoding='utf-8').read())` → **OK**
- Dashboard: `render_analytics_tab` now contains the `_render_uhi_subsection()`
  block (3 KPI cards: Mean Urban Temp, Mean Green Temp, Cooling Effect with
  'Trees cool by 0.69°C' badge; two scatter figures side by side via
  st.columns(2); closing st.caption on proxy LST / Landsat 8 Band 10),
  inserted after the priority-zone table and before the existing NDVI/NDBI
  scatter.
- Commit: `ddd0c06` "feat: add UHI correlation analysis with LST proxy and
  dashboard scatter section"

## Feature 6 — U-Net segmentation (10/11/12)

Run `.\venv\Scripts\python.exe 10_generate_masks.py`:
- `Wrote 169 masks to data/masks`, chip_index.csv updated with mask_path
  (169 rows × 13 columns)
- Ground-truth green pixel coverage: 32.12%
- `(Get-ChildItem data\masks\*.npy).Count` → **169**, `*.png` → **169**

Run `.\venv\Scripts\python.exe 11_train_unet.py` (full 20-epoch run,
completed 2026-12-07 18:35:58, ~60 min wall on CPU):
- `models/unet_best.pth` written (best-by-val-Dice, epoch 20)
- `models/unet_train_log.csv` → **20 epochs**; final: val_iou 0.9435,
  val_dice 0.9709 (epoch 20)
- `models/unet_training_curves.png` written
- Architecture: 4-level encoder 64/128/256/512, bottleneck 1024, 4-level
  decoder, final Conv2d(64,1,1)+Sigmoid, 11 input channels; BCE+Dice 0.5/0.5,
  Adam lr 1e-4, 20 epochs, 80/20 split seed 42, per-band norm from
  models/norm_stats.npy.
- Note: `models/unet_best.pth` is covered by the existing `.gitignore` rule
  `models/*.pth` (same policy as the ResNet-18 `best_model.pth`); the file
  exists on disk as required.

Run `.\venv\Scripts\python.exe 12_unet_predict.py`:
- `Wrote data/unet_predictions (169 predictions)`, `data/unet_results.csv`
  (169 rows)
- `Mean IoU : 0.9400`, `Mean Dice: 0.9690`, `Mean predicted green coverage:
  31.70%`
- `(Get-ChildItem data\unet_predictions\*.png).Count` → **169**,
  `*.npy` → **169**; `@(Import-Csv data\unet_results.csv).Count` → **169**
  with columns tile_id, iou, dice, green_pixel_pct_pred, green_pixel_pct_true.

Dashboard: `render_segmentation_tab` ('Segmentation' tab, between Analytics
and Custom AOI): 3 KPI cards (Mean IoU, Mean Dice, Green Pixel Coverage %),
Segmentation Explorer (RGB | NDVI ground-truth mask | U-Net predicted
overlay side by side via st.columns(3)), ResNet-18 vs U-Net benchmark table
(ResNet-18: 97.63% accuracy, N/A IoU/Dice, 11-band 256×256 → binary label;
U-Net: N/A accuracy, mean IoU/Dice from results, → 256×256 mask), Folium
IoU map (green high / red low, center [12.9716, 77.5946], zoom 11, LayerControl
topright collapsed).

`ast.parse` on app/app.py → **OK**.

Commit: `92071a8` "feat: add U-Net pixel-level segmentation with masks,
training, predictions and Segmentation tab" (684 files: scripts 10/11/12,
data/masks/ 338, data/unet_predictions/ 338, data/unet_results.csv,
models/unet_train_log.csv, models/unet_training_curves.png, chip_index.csv,
app/app.py).

## Feature 7 — Custom AOI (app only)

- `app/app.py` contains `folium.plugins.Draw` (line ~1947) and
  `all_drawings` (st_folium `returned_objects=["all_drawings"]`, key
  `aoi_map`).
- Draw options: polygon + rectangle only (polyline/circle/marker disabled).
- Base map: CartoDB positron + Google Satellite toggle; prediction tiles as
  semi-transparent background (fill_opacity 0.2); BBMP ward boundaries from
  data/ward_boundaries.geojson.
- Headless test of `_drawings_to_polygons` (imported app/app.py module):
  polygon-ring input → valid shapely Polygon (bounds (77.55, 12.98, 77.65,
  13.05)), rectangle input → same; `Point(77.6, 13.0)` contained, distant
  point not contained. Empty/None input → [].
- Headless folium smoke: Draw plugin + GeoJson ward layer render OK.
- UI: 4 dark KPI cards (tiles inside, green tiles, green cover %, green area
  km² at (256·0.01)² km² per tile), matching-tile table with labels,
  Reset button (`st.session_state.pop('aoi_map')` + `st.rerun()`),
  'Draw a shape on the map to see statistics' info when no shape, and a
  warning when the shape contains no tile centroids.
- Tab order now: Map | Tile Explorer | Change Detection | Analytics (UHI
  inside) | Segmentation | Custom AOI | Model Report | About.
- Note: because Features 6 and 7 both live in app/app.py, the Custom AOI tab
  code is part of commit `92071a8` (no separate scripts exist for this
  feature).

## Full-pipeline confirmation run (final step, in order)

1. `.\venv\Scripts\python.exe 09_uhi_analysis.py` → 169 rows + both PNGs
   (identical, seeded).
2. `.\venv\Scripts\python.exe 10_generate_masks.py` → 169 masks + chip_index
   mask_path.
3. `.\venv\Scripts\python.exe 11_train_unet.py` → full 20-epoch run
   completed earlier this session (log: 20 epochs, val_dice 0.9709);
   committed script is byte-identical to the one that ran (no edits after
   training).
4. `.\venv\Scripts\python.exe 12_unet_predict.py` → 169 predictions, results
   169 rows (rerun after the ordered 09/10 passes, mean IoU 0.9400 / Dice
   0.9690 confirmed again).

App boot: `streamlit run app/app.py --server.port 8511 --server.headless true`
→ HTTP 200 on http://localhost:8511 (all 8 tabs render); instance stopped
after the check.

Untouched scripts: `git diff --stat ccf7b9c..HEAD -- 01..08*.py` → empty
(scripts 01–08 unmodified this round).

Final `ast.parse(open('app/app.py', encoding='utf-8').read())` → **OK**.

Nothing pushed: `origin/main` still points at `ccf7b9c` (round-1 head).
