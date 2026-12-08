"""
app/brief_generator.py
----------------------
Generates a clean, 1-page print-ready HTML Bengaluru Canopy Executive Brief
(use browser Print -> Save as PDF) summarizing citywide KPIs, 2019-2024 net
canopy change, WHO 9 m^2/capita compliance, top-5 heat-risk zones, and
high-risk lakes.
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
    change_rows: list = None,
) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    # 2019-2024 Net Canopy Change KPIs
    change_rows = change_rows or []
    n_chg = len(change_rows)
    n_loss = sum(1 for r in change_rows if r.get("change_type") == "canopy_loss")
    n_gain = sum(1 for r in change_rows if r.get("change_type") == "canopy_gain")
    net_tiles = n_gain - n_loss
    tile_km2 = (256 * 0.01) ** 2
    net_km2 = net_tiles * tile_km2
    net_pct = (net_tiles / max(n_chg, 1)) * 100.0
    deltas = [float(r["delta_ndvi"]) for r in change_rows if r.get("delta_ndvi") not in (None, "")]
    mean_delta_ndvi = (sum(deltas) / len(deltas)) if deltas else 0.0
    chg_sign = "+" if net_tiles > 0 else ""

    # WHO 9 m^2/capita & 3-30-300 Equity KPIs
    n_zones = len(equity_rows)
    n_who = sum(1 for r in equity_rows if float(r.get("dense_m2_per_capita", 0)) >= 9.0)
    mean_who_m2 = (
        sum(float(r.get("dense_m2_per_capita", 0)) for r in equity_rows) / max(n_zones, 1)
    )
    mean_eq_score = (
        sum(float(r.get("equity_3_30_300_score", 0)) for r in equity_rows) / max(n_zones, 1)
    )

    worst_wards = sorted(equity_rows, key=lambda r: float(r.get("dense_m2_per_capita", 0)))[:5]
    risk_lakes = sorted(
        [r for r in lake_rows if r.get("algal_risk") == "High"],
        key=lambda r: float(r.get("buffer_100m_green_pct", 100)),
    )[:5]
    top_prio = sorted(priority_rows, key=lambda r: int(r.get("rank", 99)))[:5]

    def tr_list(rows, cols):
        out = []
        for r in rows:
            tds = "".join(f"<td>{r.get(c, '')}</td>" for c in cols)
            out.append(f"<tr>{tds}</tr>")
        return "\n".join(out)

    ward_html = tr_list(
        worst_wards,
        ["ward_name", "dense_canopy_pct", "dense_m2_per_capita", "mean_park_dist_m", "equity_3_30_300_score"],
    )
    lake_html = tr_list(
        risk_lakes,
        ["lake_name", "area_ha", "mean_ndci", "buffer_100m_green_pct", "buffer_300m_green_pct"],
    )
    prio_html = tr_list(top_prio, ["rank", "tile_id", "heat_risk_score"])

    patches = eco_summary.get("total_patches_ge_2ha", 0) if eco_summary else 0
    comps = eco_summary.get("connected_components", 0) if eco_summary else 0
    lpi = eco_summary.get("largest_patch_index_pct", 0) if eco_summary else 0
    high_risk_count = sum(1 for r in lake_rows if r.get("algal_risk") == "High")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Bengaluru Canopy Executive Brief</title>
  <style>
    @page {{ size: A4 portrait; margin: 10mm; }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: 'Segoe UI', Inter, Arial, sans-serif;
      color: #0f172a;
      margin: 18px auto;
      max-width: 900px;
      line-height: 1.38;
      font-size: 11.5px;
      background: #ffffff;
    }}
    .hdr {{
      border-bottom: 2.5px solid #10b981;
      padding-bottom: 8px;
      margin-bottom: 12px;
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 12px;
    }}
    .hdr h1 {{ margin: 0; font-size: 19px; color: #064e3b; letter-spacing: -0.3px; }}
    .meta {{ font-size: 10.5px; color: #475569; margin-top: 2px; }}
    .print-btn {{
      background: #065f46;
      color: #ffffff;
      border: none;
      border-radius: 5px;
      padding: 6px 12px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 9px;
      margin-bottom: 12px;
    }}
    .kpi {{
      border: 1px solid #cbd5e1;
      border-left: 3.5px solid #10b981;
      border-radius: 5px;
      padding: 8px 10px;
      background: #f8fafc;
    }}
    .kpi.warn {{ border-left-color: #ef4444; }}
    .kpi.info {{ border-left-color: #0284c7; }}
    .kpi.amber {{ border-left-color: #f59e0b; }}
    .kpi .lbl {{ font-size: 9px; text-transform: uppercase; color: #64748b; font-weight: 700; letter-spacing: 0.4px; }}
    .kpi .val {{ font-size: 16px; font-weight: 700; color: #0f172a; margin: 2px 0; }}
    .kpi .sub {{ font-size: 9.5px; color: #475569; }}
    .grid-2 {{
      display: grid;
      grid-template-columns: 1.25fr 1fr;
      gap: 12px;
      margin-bottom: 10px;
    }}
    h2 {{
      font-size: 12.5px;
      color: #065f46;
      border-bottom: 1px solid #e2e8f0;
      padding-bottom: 3px;
      margin: 8px 0 5px 0;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 10.5px; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 4px 6px; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    .summary-strip {{
      background: #f0fdf4;
      border: 1px solid #bbf7d0;
      border-radius: 5px;
      padding: 7px 10px;
      font-size: 10.5px;
      color: #064e3b;
      margin-bottom: 10px;
    }}
    .note {{ font-size: 9.5px; color: #64748b; margin-top: 8px; border-top: 1px solid #e2e8f0; padding-top: 6px; }}
    @media print {{
      body {{ margin: 0; max-width: 100%; }}
      .no-print {{ display: none !important; }}
    }}
  </style>
</head>
<body>
  <div class="hdr">
    <div>
      <h1>Bengaluru Canopy Intelligence &mdash; Executive Brief</h1>
      <div class="meta">Sentinel-2 L2A (10 m, Feb&ndash;Apr 2024 vs 2019) &bull; AOI [77.45&deg;&ndash;77.75&deg;E, 12.83&deg;&ndash;13.14&deg;N] &bull; Generated {now_str}</div>
    </div>
    <button class="print-btn no-print" onclick="window.print()">Print / Save as PDF</button>
  </div>

  <div class="kpis">
    <div class="kpi warn">
      <div class="lbl">2019&ndash;2024 Net Canopy Change</div>
      <div class="val">{chg_sign}{net_tiles} tiles ({chg_sign}{net_km2:.1f} km&sup2;)</div>
      <div class="sub">{n_loss} lost vs {n_gain} gained ({chg_sign}{net_pct:.1f}% | &Delta;NDVI {mean_delta_ndvi:+.4f})</div>
    </div>
    <div class="kpi">
      <div class="lbl">WHO 9 m&sup2;/Capita Score</div>
      <div class="val">{n_who} / {n_zones} Zones</div>
      <div class="sub">Mean {mean_who_m2:.1f} m&sup2;/resident &bull; 3-30-300 avg {mean_eq_score:.1f}/100</div>
    </div>
    <div class="kpi amber">
      <div class="lbl">Citywide Canopy &amp; Models</div>
      <div class="val">{coverage_pct:.1f}% ({green_area_km2:.0f} km&sup2;)</div>
      <div class="sub">{n_green}/{n_total} green tiles &bull; ResNet {acc:.1f}% | U-Net 0.641 mIoU</div>
    </div>
    <div class="kpi info">
      <div class="lbl">Lakes &amp; Canopy Network</div>
      <div class="val">{len(lake_rows)} Lakes ({high_risk_count} High Risk)</div>
      <div class="sub">{patches:,} canopy patches (&ge;2 ha) &bull; {comps} clusters &bull; LPI {lpi:.2f}%</div>
    </div>
  </div>

  <div class="summary-strip">
    <b>Key Findings:</b> Across 169 Sentinel-2 chips (10 m resolution), dense urban expansion drove <b>{n_loss} canopy-loss tiles</b> vs <b>{n_gain} gain tiles</b> (2019&ndash;2024). While <b>{n_who} of {n_zones}</b> planning zones meet the WHO 9 m&sup2;/capita dense-canopy threshold, high-density hubs like Rajajinagar ({worst_wards[0].get('dense_m2_per_capita', '') if worst_wards else ''} m&sup2;/capita) and <b>{high_risk_count} High-NDCI lakes</b> require immediate riparian and heat-island intervention.
  </div>

  <div class="grid-2">
    <div>
      <h2>1. High-Risk Lakes (High NDCI &amp; Encroached Buffers)</h2>
      <table>
        <thead><tr><th>Lake</th><th>Area (ha)</th><th>NDCI</th><th>100m Green %</th><th>300m Green %</th></tr></thead>
        <tbody>{lake_html}</tbody>
      </table>
    </div>
    <div>
      <h2>2. Top-5 Heat-Risk Afforestation Zones</h2>
      <table>
        <thead><tr><th>Rank</th><th>Tile ID</th><th>Heat Risk Score</th></tr></thead>
        <tbody>{prio_html}</tbody>
      </table>
    </div>
  </div>

  <h2>3. Lowest Dense-Canopy Zones (WHO 9 m&sup2;/Capita &amp; 3-30-300 Priority)</h2>
  <table>
    <thead><tr><th>Zone</th><th>Dense Canopy %</th><th>Dense m&sup2;/Capita</th><th>Mean Park Dist (m)</th><th>3-30-300 Score</th></tr></thead>
    <tbody>{ward_html}</tbody>
  </table>

  <div class="note">
    Sources: Sentinel-2 L2A 2019/2024 composites, 10-band Spatial-CV 5-Class U-Net, NetworkX canopy graph (16_lakes_and_connectivity.py), and 24-zone equity model (18_green_equity.py). Open this HTML in Chrome/Edge and press Print &rarr; Save as PDF for 1-page A4 distribution.
  </div>
</body>
</html>
"""
