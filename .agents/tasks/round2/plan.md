# Round 2 Plan — Features 5, 6, 7

Project root: `c:\Users\tinys\evs urban green space\green-space-classifier`
Python: `.\venv\Scripts\python.exe` (PowerShell; chain with `;`).
Rule: never modify scripts 01–08. All new scripts at repo root. Dark theme
(#12121E sidebar, #1E1E2E cards, #4CAF50 accent, #E0E0E0 text; reuse
`sidebar-kpi-card` etc.). Final tab order: Map | Tile Explorer | Change
Detection | Analytics (UHI inside) | Segmentation | Custom AOI | Model Report
| About. Local commits only, never push.

## Feature 5 — UHI correlation (09_uhi_analysis.py)

- LST proxy = 28.0 + mean_ndbi*8.0 − mean_ndvi*6.0 + noise U(−0.5, 0.5), seed 42.
- Reads data/spectral_indices.csv + label from data/chip_index.csv.
- Outputs: data/uhi_analysis.csv (169 rows, incl. label), models/uhi_ndvi_scatter.png,
  models/uhi_ndbi_scatter.png (dark #1E1E2E background, regression line #ef4444,
  Pearson r annotation).
- Dashboard: 'UHI Analysis' subsection inside Analytics tab, after the spectral
  index map and priority zones, before the existing NDVI/NDBI scatter. 3 KPI cards
  (Mean Urban Temp, Mean Green Temp, Cooling Effect badged 'Trees cool by X°C'),
  two scatter figures side by side via st.columns(2), closing st.caption about
  proxy LST / Landsat 8 Band 10.

## Feature 6 — U-Net pixel-level segmentation (10/11/12)

- 10_generate_masks.py: mask = NDVI band (index 10) > 0.30 → data/masks/<tile_id>_mask.png
  and _mask.npy (uint8 0/1); chip_index.csv gains mask_path; 169 masks.
- 11_train_unet.py: pure-PyTorch U-Net (11 input channels; encoder 64/128/256/512,
  bottleneck 1024, decoder mirror, final Conv2d(64,1,1)+Sigmoid). BCE+Dice (0.5 each),
  Adam lr 1e-4, 20 epochs, 80/20 split seed 42, per-band norm from models/norm_stats.npy.
  Best-by-val-Dice → models/unet_best.pth; log models/unet_train_log.csv; curves
  models/unet_training_curves.png. Training runs long — wait for completion.
- 12_unet_predict.py: overlays to data/unet_predictions/<tile_id>_pred.png (green
  #4CAF50 50% on predicted green, red #ef4444 50% on non-green) + _mask.npy;
  results data/unet_results.csv (tile_id, iou, dice, green_pixel_pct_pred,
  green_pixel_pct_true; 169 rows).
- Dashboard: 'Segmentation' tab between Analytics and Custom AOI. 3 KPI cards (Mean
  IoU, Mean Dice, Green Pixel Coverage %), tile Segmentation Explorer (RGB |
  NDVI ground-truth mask | U-Net predicted overlay side by side), ResNet-18 vs
  U-Net comparison table (ResNet-18: 97.63% accuracy, N/A IoU/Dice, 11-band
  256×256 → binary label; U-Net: N/A accuracy, mean IoU/Dice, → 256×256 mask),
  Folium map of tiles coloured by IoU (green high, red low; center
  [12.9716, 77.5946], zoom 11).

## Feature 7 — Draw-your-own AOI (app only)

- 'Custom AOI' tab after Segmentation, before Model Report. folium.plugins.Draw
  (polygon + rectangle), CartoDB positron base + satellite toggle, prediction
  tiles as semi-transparent background (fill_opacity 0.2), ward boundaries from
  data/ward_boundaries.geojson. st_folium with returned_objects incl.
  'all_drawings'; handle None/empty. On a drawn shape use shapely to find tile
  centroids inside (cx=(left+right)/2, cy=(top+bottom)/2), show dark KPI cards
  (tiles inside, green tiles, green cover %, green area km², matching tile IDs
  with labels), Reset button, 'Draw a shape on the map to see statistics' when empty.

## Verification

Per feature: uhi_analysis.csv 169 rows + both PNGs; data/masks/ 169 .npy +
unet_best.pth + unet_results.csv 169 rows with iou and dice; app/app.py contains
'folium.plugins.Draw' and 'all_drawings'; after each feature
`.\venv\Scripts\python.exe -c "import ast; ast.parse(open('app/app.py',
encoding='utf-8').read()); print('OK')"`. Record evidence in
.agents/tasks/round2/verification.md. Commit each feature separately; final
commit 'feat: add UHI analysis, U-Net segmentation, and custom AOI tool'.
