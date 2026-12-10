"""Navigation and presentation for the Streamlit dashboard."""

import base64
from html import escape
from pathlib import Path

import streamlit as st


APP_DIR = Path(__file__).resolve().parent
HERO_IMAGE = APP_DIR.parent / "assets" / "dashboard-bengaluru.jpg"
WORKSPACES = {
    "Overview & Map": "Explore the satellite map, green-space access, and vegetation change.",
    "Decision Lab": "Allocate a planting budget, compare school walks, and check satellite predictions in the field.",
    "Ecosystem Explorer": "Explore Bengaluru’s green spaces, urban heat, and lake surroundings on a single map.",
    "AI Models": "Inspect land-cover predictions, compare segmentation models, and review their performance.",
    "Urban Ecology": "Explore lake health, habitat connectivity, and urban surface heat.",
    "Custom AOI Lab": "Draw or search for an area to analyze local vegetation and surface conditions.",
    "Copilot & Briefs": "Ask questions about the Bengaluru dataset or create an executive brief.",
}
WORKSPACE_LINKS = {"decision": "Decision Lab", "ecosystem": "Ecosystem Explorer"}


def dashboard_style():
    css = (APP_DIR / "dashboard.css").read_text(encoding="utf-8")
    return f"<style>{css}</style>"


@st.cache_data(show_spinner=False)
def overview_image_style():
    encoded = base64.b64encode(HERO_IMAGE.read_bytes()).decode("ascii")
    return f"""<style>
    .st-key-overview_hero {{ --overview-image: url('data:image/jpeg;base64,{encoded}'); }}
    </style>"""


def dashboard_navigation():
    with st.sidebar:
        st.markdown(
            """
            <div class="dashboard-brand">
              <span class="dashboard-brand-icon" aria-hidden="true"></span>
              <div>
                <div class="dashboard-brand-name">Canopy Intelligence</div>
                <div class="dashboard-brand-location">Bengaluru GIS</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        names = list(WORKSPACES)
        first_workspace = WORKSPACE_LINKS.get(st.query_params.get("workspace"), names[0])
        return st.radio("Workspace", names, index=names.index(first_workspace), key="main_workspace")


def open_decision_lab():
    st.session_state["main_workspace"] = "Decision Lab"


def render_dashboard_header(workspace, tile_count, green_count, coverage_pct, zone_count, lake_count):
    if workspace != "Overview & Map":
        st.markdown(
            f"""
            <div class="workspace-heading">
              <h1>{escape(workspace)}</h1>
              <p>{escape(WORKSPACES[workspace])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown(overview_image_style(), unsafe_allow_html=True)
    with st.container(key="overview_hero"):
        st.markdown(
            """
            <div class="overview-copy">
              <div class="overview-source">Sentinel-2 · 10 m · Feb–Apr 2024</div>
              <h1>Bengaluru’s<br>urban canopy</h1>
              <p>Explore vegetation, surface heat, and access to green space across the city.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Open Decision Lab →", type="primary", key="open_decision_demo", on_click=open_decision_lab)

    metrics = [
        ("Satellite tiles", str(tile_count), f"{green_count} green · {tile_count - green_count} other"),
        ("Green-classified share", f"{coverage_pct:.1f}%", "Of mapped tiles"),
        ("Equity zones", str(zone_count), "Green-space access"),
        ("Lakes screened", str(lake_count), "Lake and shoreline analysis"),
    ]
    cards = "".join(
        '<div class="overview-stat">'
        f'<div class="overview-stat-label">{label}</div>'
        f'<div class="overview-stat-value">{value}</div>'
        f'<div class="overview-stat-detail">{detail}</div>'
        '</div>'
        for label, value, detail in metrics
    )
    st.markdown(f'<div class="overview-stats" aria-label="Dataset summary">{cards}</div>', unsafe_allow_html=True)
