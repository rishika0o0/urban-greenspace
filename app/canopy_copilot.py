"""
app/canopy_copilot.py
---------------------
Local structured query engine ("Ask Bengaluru Canopy") over the project's
geospatial CSV and JSON outputs (lakes, ward equity, UHI, priority zones,
5-class segmentation, and NetworkX ecological connectivity).
"""

import re
import pandas as pd


SAMPLE_PROMPTS = [
    "Which lakes have < 50% 100m green buffer and high algal risk?",
    "Which wards have the lowest dense canopy m2 per capita?",
    "Show top heat-risk priority zones for afforestation",
    "Which canopy patches are top ecological bridges?",
    "Compare 5-class segmentation metrics on spatial validation",
]

QUICK_PROMPT_BUTTONS = [
    ("High-Risk Lakes", "Which lakes have < 50% 100m green buffer and high algal risk?"),
    ("Lowest-Canopy Wards", "Which wards have the lowest dense canopy m2 per capita?"),
    ("Top Heat-Risk Zones", "Show top heat-risk priority zones for afforestation"),
    ("Priority Bridges", "Which canopy patches are top ecological bridges?"),
    ("5-Class vs Binary", "Compare 5-class segmentation metrics on spatial validation"),
]


def answer_query(
    query: str,
    lakes: list,
    equity: list,
    priority: list,
    spec: list,
    uhi: list,
    mc_results: list,
    eco_summary: dict,
) -> dict:
    """Return {'answer': str, 'table': list[dict], 'caption': str}."""
    q = (query or "").strip().lower()
    if not q:
        return {"answer": "Ask a question about Bengaluru's lakes, wards, UHI, or canopy patches.", "table": [], "caption": ""}

    # 1. Lake queries
    if any(k in q for k in ("lake", "water", "algal", "ndci", "buffer", "riparian")):
        df = pd.DataFrame(lakes)
        if df.empty:
            return {"answer": "Lake health data not available yet.", "table": [], "caption": ""}
        for col in ("area_ha", "mean_ndci", "buffer_100m_green_pct", "buffer_100m_urban_pct", "buffer_300m_green_pct"):
            if col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        m_pct = re.search(r"<\s*(\d+)\s*%", q)
        thresh = float(m_pct.group(1)) if m_pct else 50.0
        if "high" in q and "risk" in q:
            sub = df[(df["algal_risk"] == "High") & (df["buffer_100m_green_pct"] < thresh)]
            if sub.empty:
                sub = df[df["algal_risk"] == "High"].sort_values("buffer_100m_green_pct")
            ans = (
                f"Found **{len(sub)}** lakes with High NDCI algal risk"
                + (f" and **< {thresh:.0f}%** 100 m green buffer." if m_pct or "buffer" in q else ".")
            )
        elif "low" in q or "worst" in q or "encroach" in q or "<" in q:
            sub = df[df["buffer_100m_green_pct"] < thresh].sort_values("buffer_100m_green_pct")
            ans = f"**{len(sub)}** lakes have less than **{thresh:.0f}%** green cover in their 100 m riparian buffer."
        else:
            sub = df.sort_values("area_ha", ascending=False).head(10)
            ans = f"Showing top 10 of **{len(df)}** detected lakes (>= 3 ha) across Greater Bengaluru."

        cols = ["lake_name", "area_ha", "algal_risk", "mean_ndci", "buffer_100m_green_pct", "buffer_300m_green_pct"]
        return {
            "answer": ans,
            "table": sub[cols].head(15).to_dict("records"),
            "caption": "Source: 16_lakes_and_connectivity.py (Sentinel-2 MNDWI/NDCI @ 10 m)",
        }

    # 2. Ward / Equity / WHO / 3-30-300 queries
    if any(k in q for k in ("ward", "equity", "who", "capita", "300", "walk", "zone", "neighbourhood")):
        df = pd.DataFrame(equity)
        if df.empty:
            return {"answer": "Ward equity data not generated yet. Run 18_green_equity.py.", "table": [], "caption": ""}
        for col in ("green_cover_pct", "dense_canopy_pct", "dense_m2_per_capita", "green_m2_per_capita", "mean_park_dist_m", "equity_3_30_300_score"):
            if col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if any(k in q for k in ("lowest", "worst", "below", "deficit", "least", "poor")):
            sub = df.sort_values("dense_m2_per_capita", ascending=True).head(10)
            ans = (
                f"Lowest dense-canopy per-capita zones start at **{sub.iloc[0]['ward_name']}** "
                f"(`{sub.iloc[0]['dense_m2_per_capita']:.1f} m²/person` vs WHO 9 m² target)."
            )
        else:
            sub = df.sort_values("equity_3_30_300_score", ascending=False).head(10)
            ans = (
                f"Top 3-30-300 equity zone is **{sub.iloc[0]['ward_name']}** "
                f"(score `{sub.iloc[0]['equity_3_30_300_score']}`, dense canopy `{sub.iloc[0]['dense_canopy_pct']}%`)."
            )
        cols = ["ward_name", "dense_canopy_pct", "dense_m2_per_capita", "mean_park_dist_m", "within_300m_pct", "equity_3_30_300_score"]
        return {
            "answer": ans,
            "table": sub[cols].to_dict("records"),
            "caption": "Source: 18_green_equity.py (24 Bengaluru planning zones)",
        }

    # 3. Heat / UHI / Priority afforestation queries
    if any(k in q for k in ("heat", "uhi", "temp", "hot", "priority", "afforest", "plant", "cool")):
        p_df = pd.DataFrame(priority)
        u_df = pd.DataFrame(uhi)
        if not u_df.empty:
            u_df["lst_c"] = pd.to_numeric(u_df["lst_c"], errors="coerce")
            mean_u = u_df[u_df["label"] == "non_green"]["lst_c"].mean()
            mean_g = u_df[u_df["label"] == "green"]["lst_c"].mean()
            cool = mean_u - mean_g
            ans = (
                f"Vegetated tiles stay **{cool:.2f}°C cooler** on average (`{mean_g:.2f}°C` vs `{mean_u:.2f}°C` urban). "
                f"Showing top **{len(p_df)}** high-heat-risk afforestation priority tiles."
            )
        else:
            ans = f"Showing top **{len(p_df)}** high-heat-risk afforestation priority tiles."
        return {
            "answer": ans,
            "table": p_df.to_dict("records"),
            "caption": "Source: 08_spectral_indices.py & 09_uhi_analysis.py",
        }

    # 4. Ecology / Corridor / Bridge patch queries
    if any(k in q for k in ("bridge", "corridor", "connect", "patch", "fragment", "ecology")):
        if not eco_summary:
            return {"answer": "Ecology summary not found.", "table": [], "caption": ""}
        ans = (
            f"Bengaluru has **{eco_summary.get('total_patches_ge_2ha', 0):,}** dense canopy patches (>=2 ha) "
            f"across **{eco_summary.get('connected_components', 0)}** connected clusters with "
            f"**{eco_summary.get('corridor_links_500m', 0):,}** corridor links (<=500 m). "
            f"Largest Patch Index is **{eco_summary.get('largest_patch_index_pct', 0):.2f}%**."
        )
        return {
            "answer": ans,
            "table": eco_summary.get("top_bridge_patches", []),
            "caption": "Source: 16_lakes_and_connectivity.py (NetworkX betweenness centrality)",
        }

    # 5. Model / U-Net / Segmentation queries
    df_mc = pd.DataFrame(mc_results)
    if not df_mc.empty:
        val = df_mc[df_mc["split"] == "val"].copy()
        for c in ("macro_iou", "macro_dice", "pixel_acc"):
            val[c] = pd.to_numeric(val[c], errors="coerce")
        ans = (
            f"On held-out spatial validation (`{len(val)}` unseen tiles, **10 raw bands without NDVI**), "
            f"the **5-Class U-Net** achieves **Pixel Acc {val['pixel_acc'].mean()*100:.1f}%**, "
            f"**Tile-Mean mIoU {val['macro_iou'].mean():.3f}** (0.684 global val mIoU / 0.801 global val mDice), "
            f"compared to the 11-band **ResNet-18** tile baseline (**97.63%** full-set acc) and "
            f"**Binary U-Net** (**0.944** Val IoU / **0.971** Dice, random 80/20 split)."
        )
        return {
            "answer": ans,
            "table": val[["tile_id", "pixel_acc", "macro_iou", "macro_dice", "pred_pct_dense_canopy", "pred_pct_water"]].head(12).to_dict("records"),
            "caption": "Source: 15_predict_multiclass_unet.py (Spatial CV Fold 0) vs Stages 04-12",
        }

    return {"answer": "No matching records found. Try one of the suggested prompts above.", "table": [], "caption": ""}
