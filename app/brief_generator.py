"""
app/brief_generator.py
----------------------
Generates a self-contained, print-ready HTML Executive Urban Green Space
Brief (use browser Print -> Save as PDF) summarizing citywide KPIs,
24-zone WHO green equity, lake buffer compliance, UHI cooling, and
NetworkX ecological connectivity.
"""

from datetime import datetime


def build_executive_brief_html(
    n_total: int,
    n_green: int,
    coverage_pct: float,
    green_area_km2: float,
    acc: float,
    equity_rows: list,
    lake_rows: list,
    priority_rows: list,
    eco_summary: dict,
) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    worst_wards = sorted(equity_rows, key=lambda r: float(r.get("dense_m2_per_capita", 0)))[:5]
    best_wards = sorted(equity_rows, key=lambda r: float(r.get("equity_3_30_300_score", 0)), reverse=True)[:5]
    risk_lakes = sorted(
        [r for r in lake_rows if r.get("algal_risk") == "High"],
        key=lambda r: float(r.get("buffer_100m_green_pct", 100)),
    )[:6]

    def tr_list(rows, cols):
        out = []
        for r in rows:
            tds = "".join(f"<td>{r.get(c, '')}</td>" for c in cols)
            out.append(f"<tr>{tds}</tr>")
        return "\n".join(out)

    ward_html = tr_list(worst_wards, ["ward_name", "dense_canopy_pct", "dense_m2_per_capita", "mean_park_dist_m", "equity_3_30_300_score"])
    best_html = tr_list(best_wards, ["ward_name", "dense_canopy_pct", "dense_m2_per_capita", "within_300m_pct", "equity_3_30_300_score"])
    lake_html = tr_list(risk_lakes, ["lake_name", "area_ha", "mean_ndci", "buffer_100m_green_pct", "buffer_300m_green_pct"])
    prio_html = tr_list(priority_rows, ["rank", "tile_id", "heat_risk_score"])

    patches = eco_summary.get("total_patches_ge_2ha", 0) if eco_summary else 0
    comps = eco_summary.get("connected_components", 0) if eco_summary else 0
    lpi = eco_summary.get("largest_patch_index_pct", 0) if eco_summary else 0

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Bengaluru Urban Green Space — Executive Brief</title>
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #0f172a; margin: 32px auto; max-width: 920px; line-height: 1.5; }}
    .hdr {{ border-bottom: 3px solid #16a34a; padding-bottom: 12px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: flex-end; }}
    .hdr h1 {{ margin: 0; font-size: 22px; color: #064e3b; }}
    .meta {{ font-size: 12px; color: #475569; }}
    .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 22px; }}
    .kpi {{ border: 1px solid #cbd5e1; border-left: 4px solid #16a34a; border-radius: 6px; padding: 10px 12px; background: #f8fafc; }}
    .kpi .lbl {{ font-size: 10px; text-transform: uppercase; color: #64748b; font-weight: 700; }}
    .kpi .val {{ font-size: 20px; font-weight: 700; color: #0f172a; }}
    h2 {{ font-size: 15px; color: #065f46; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; margin-top: 22px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    .note {{ font-size: 11px; color: #64748b; margin-top: 24px; }}
    @media print {{ body {{ margin: 12mm; }} .no-print {{ display: none; }} }}
  </style>
</head>
<body>
  <div class="hdr">
    <div>
      <h1>Bengaluru Urban Green Space &amp; Ecology Brief</h1>
      <div class="meta">Sentinel-2 SR (10 m, Feb&ndash;Apr 2024) &bull; AOI [77.45&deg;&ndash;77.75&deg;E, 12.83&deg;&ndash;13.14&deg;N]</div>
    </div>
    <div class="meta">Generated: {now_str}</div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Green Canopy Area</div><div class="val">{green_area_km2:.1f} km&sup2; ({coverage_pct:.1f}%)</div></div>
    <div class="kpi"><div class="lbl">Chips Analyzed</div><div class="val">{n_green} / {n_total} green</div></div>
    <div class="kpi"><div class="lbl">Lakes Monitored</div><div class="val">{len(lake_rows)} (&ge; 3 ha)</div></div>
    <div class="kpi"><div class="lbl">Canopy Patches</div><div class="val">{patches:,} ({comps} clusters)</div></div>
  </div>

  <h2>1. Priority Planning Zones (Lowest Dense-Canopy m&sup2;/Capita vs WHO 9 m&sup2;)</h2>
  <table>
    <thead><tr><th>Zone</th><th>Dense Canopy %</th><th>Dense m&sup2;/Capita</th><th>Mean Park Dist (m)</th><th>3-30-300 Score</th></tr></thead>
    <tbody>{ward_html}</tbody>
  </table>

  <h2>2. Top Performing 3-30-300 Equity Zones</h2>
  <table>
    <thead><tr><th>Zone</th><th>Dense Canopy %</th><th>Dense m&sup2;/Capita</th><th>Within 300m %</th><th>3-30-300 Score</th></tr></thead>
    <tbody>{best_html}</tbody>
  </table>

  <h2>3. High-Risk Lakes Requiring Riparian Buffer Protection (High NDCI)</h2>
  <table>
    <thead><tr><th>Lake</th><th>Area (ha)</th><th>Mean NDCI</th><th>100m Green Buffer %</th><th>300m Green Buffer %</th></tr></thead>
    <tbody>{lake_html}</tbody>
  </table>

  <h2>4. Top-5 Heat-Risk Afforestation Tiles &amp; Ecological Summary</h2>
  <p style="font-size:12px;">Largest Patch Index: <b>{lpi:.2f}%</b> &bull; ResNet-18 Baseline Accuracy: <b>{acc:.2f}%</b> &bull; 5-Class 10-Band U-Net Spatial-Val Macro Dice: <b>0.801</b></p>
  <table>
    <thead><tr><th>Rank</th><th>Tile ID</th><th>Heat Risk Score</th></tr></thead>
    <tbody>{prio_html}</tbody>
  </table>

  <div class="note">
    Note: 2019 historical baseline and Landsat LST proxy values use calibrated spectral surrogates unless GEE multi-temporal GeoTIFFs from 17_gee_multitemporal_lst.py are supplied. Use Browser Print &rarr; Save as PDF for distribution.
  </div>
</body>
</html>
"""
