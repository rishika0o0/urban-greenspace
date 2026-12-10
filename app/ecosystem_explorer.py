"""Map views and location profiles built from the project's Bengaluru datasets."""

from bisect import bisect_right
from dataclasses import dataclass
from html import escape
from math import isfinite

import folium
from folium.plugins import MarkerCluster
import streamlit as st
from streamlit_folium import st_folium

from bengaluru_places import BENGALURU_LANDMARKS


@dataclass(frozen=True)
class Theme:
    field: str
    unit: str
    breaks: tuple
    colors: tuple
    detail: str

    def format(self, value):
        if self.field == "delta_lst_c":
            return f"0 {self.unit}" if value == 0 else f"{value:+g} {self.unit}"
        return f"{value:g}{' ' + self.unit if self.unit else ''}"

    def color(self, value):
        return self.colors[bisect_right(self.breaks, value)]


THEMES = {
    "Greenness (NDVI)": Theme(
        "mean_ndvi", "", (0.20, 0.25, 0.30, 0.35),
        ("#e7e7b5", "#c0d884", "#87be63", "#479757", "#1b6243"),
        "Mean Sentinel-2 NDVI per tile (Feb–Apr 2024). Higher values indicate more vigorous or denser vegetation.",
    ),
    "Surface temperature": Theme(
        "lst_c", "°C", (36, 38, 40, 42),
        ("#fff0c2", "#f9c76b", "#ed914e", "#d24c45", "#982a40"),
        "Mean mapped surface temperature per tile. Sources are shown on hover. Surface temperature can differ from air temperature.",
    ),
    "Temperature change · 2019–2024": Theme(
        "delta_lst_c", "°C", (-2, -0.5, 0.5, 2),
        ("#28619c", "#78aacc", "#f1eee1", "#e49471", "#ba443c"),
        "2024 minus 2019 Landsat surface temperature for tiles with both years of data. The change does not identify what caused it.",
    ),
    "Lakeside vegetation": Theme(
        "buffer_100m_green_pct", "%", (20, 40, 60, 80),
        ("#efe5bb", "#c4d591", "#84b775", "#48936b", "#205b52"),
        "Lake outlines are colored by vegetation in their surrounding 100 m buffer, derived from Sentinel-2 NDVI.",
    ),
}


def number(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if isfinite(parsed) else None


@st.cache_data(show_spinner=False)
def join_tile_data(predictions, spectral, temperatures):
    spectral_by_tile = {row["tile_id"]: row for row in spectral}
    heat_by_tile = {row["tile_id"]: row for row in temperatures}
    tiles = []
    for prediction in predictions:
        tile_id = prediction["tile_id"]
        west, south, east, north = (
            number(prediction.get(key)) for key in ("left", "bottom", "right", "top")
        )
        if None in (west, south, east, north) or west >= east or south >= north:
            continue
        spectral_row = spectral_by_tile.get(tile_id, {})
        heat_row = heat_by_tile.get(tile_id, {})
        source = heat_row.get("source")
        current = number(heat_row.get("lst_c"))
        previous = number(heat_row.get("lst_2019_c"))
        measured = source == "landsat_8_9_st_b10"
        ndvi = number(spectral_row.get("mean_ndvi"))
        tiles.append({
            "tile_id": tile_id, "bounds": (west, south, east, north),
            "mean_ndvi": number(prediction.get("mean_ndvi")) if ndvi is None else ndvi,
            "lst_c": current,
            "delta_lst_c": current - previous
            if measured and current is not None and previous is not None else None,
            "heat_source": "Landsat 8/9 surface temperature" if measured else
            ("Spectral temperature estimate" if source == "spectral_proxy" else "Source unspecified"),
        })
    return tiles


def containing_tile(tiles, lat, lon):
    for tile in tiles:
        west, south, east, north = tile["bounds"]
        if west <= lon < east and south < lat <= north:
            return tile
    return {}


def site_locations(lakes):
    sites = {}
    for name in ("Cubbon Park", "Lalbagh Botanical Garden", "IISc Bengaluru Campus"):
        west, south, east, north = BENGALURU_LANDMARKS[name]
        sites[name] = {
            "name": name, "kind": "Landmark",
            "point": ((south + north) / 2, (west + east) / 2),
        }
    for row in sorted(lakes, key=lambda lake: lake["lake_name"]):
        name = row["lake_name"]
        lat = number(row.get("centroid_lat"))
        lon = number(row.get("centroid_lon"))
        if lat is not None and lon is not None:
            sites[name] = {"name": name, "kind": "Lake", "point": (lat, lon), "lake": row}
    return sites


def site_stats(site, tile):
    stats = []
    for key, label, pattern in (
        ("mean_ndvi", "Surrounding tile NDVI", ".3f"),
        ("lst_c", "Surrounding surface temperature", ".1f"),
        ("delta_lst_c", "Surface temperature change · 2019–2024", "+.1f"),
    ):
        value = tile.get(key)
        if value is not None:
            units = " °C" if key != "mean_ndvi" else ""
            stats.append((label, f"{value:{pattern}}{units}"))
    if tile.get("lst_c") is not None:
        stats.append(("Temperature source", tile["heat_source"]))
    lake = site.get("lake")
    if lake:
        for key, label, units in (
            ("area_ha", "Mapped water area", " ha"),
            ("buffer_100m_green_pct", "Vegetation in 100 m buffer", "%"),
            ("buffer_300m_green_pct", "Vegetation in 300 m buffer", "%"),
        ):
            value = number(lake.get(key))
            if value is not None:
                stats.append((label, f"{value:.1f}{units}"))
        if lake.get("algal_risk"):
            stats.append(("Satellite algal screening", lake["algal_risk"]))
    return stats


def overlay_features(theme, tiles, lake_boundaries):
    if theme.field == "buffer_100m_green_pct":
        for feature in (lake_boundaries or {}).get("features", []):
            props = feature["properties"]
            value = number(props.get(theme.field))
            if value is not None:
                yield props["lake_name"], feature["geometry"], value, "Sentinel-2 · 100 m land buffer"
        return

    for tile in tiles:
        value = tile[theme.field]
        if value is None:
            continue
        west, south, east, north = tile["bounds"]
        geometry = {"type": "Polygon", "coordinates": [
            [[west, south], [east, south], [east, north], [west, north], [west, south]]
        ]}
        source = "Sentinel-2 NDVI" if theme.field == "mean_ndvi" else tile["heat_source"]
        yield tile["tile_id"], geometry, value, source


def show_theme(map_view, layer, theme, tiles, lake_boundaries, opacity):
    features = [
        {
            "type": "Feature", "geometry": geometry,
            "properties": {
                "location": name, "value": f"{value:+.2f} °C" if theme.field == "delta_lst_c" else theme.format(value),
                "source": source, "color": theme.color(value),
            },
        }
        for name, geometry, value, source in overlay_features(theme, tiles, lake_boundaries)
    ]
    if not features:
        st.info("This layer has no data in the current project files.")
        return
    folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        name=layer, control=False,
        style_function=lambda feature: {
            "fillColor": feature["properties"]["color"], "fillOpacity": opacity,
            "color": "#344b3c", "weight": 0.7, "opacity": 0.55,
        },
        highlight_function=lambda _: {"color": "#1c3027", "weight": 2, "opacity": 1},
        tooltip=folium.GeoJsonTooltip(
            fields=["location", "value", "source"], aliases=["Location", layer, "Source"], sticky=True,
        ),
    ).add_to(map_view)


def show_site_pin(target, site, tiles, selected=False):
    stats = site_stats(site, containing_tile(tiles, *site["point"]))
    lines = "".join(f"<li>{escape(label)}: {escape(value)}</li>" for label, value in stats)
    body = f"<ul style='padding-left:18px;margin:6px 0'>{lines}</ul>" if lines else "<p>No data at this point.</p>"
    icon = "tint" if site["kind"] == "Lake" else "leaf"
    color = "green" if selected else ("blue" if site["kind"] == "Lake" else "darkgreen")
    folium.Marker(
        site["point"], tooltip=escape(site["name"]),
        popup=folium.Popup(f"<b>{escape(site['name'])}</b>{body}", max_width=320),
        icon=folium.Icon(color=color, icon=icon),
    ).add_to(target)


def render_legend(layer, theme):
    st.markdown("#### Map legend")
    st.caption(layer)
    interior = [f"{theme.format(a)} to <{theme.format(b)}" for a, b in zip(theme.breaks, theme.breaks[1:])]
    labels = [f"<{theme.format(theme.breaks[0])}", *interior, f"≥{theme.format(theme.breaks[-1])}"]
    rows = "".join(
        f'<li><span class="ecosystem-swatch" style="background:{color}"></span>{escape(label)}</li>'
        for color, label in zip(theme.colors, labels)
    )
    st.markdown(f'<ul class="ecosystem-legend">{rows}</ul>', unsafe_allow_html=True)
    st.caption(theme.detail)


def render_ecosystem_explorer(make_map, predictions, spectral, temperatures, lakes, lake_boundaries):
    tiles = join_tile_data(predictions, spectral, temperatures)
    sites = site_locations(lakes)
    with st.container(key="ecosystem_controls"):
        a, b, c = st.columns([1.2, 1.4, 0.8])
        layer = a.selectbox("Map layer", list(THEMES))
        place = b.selectbox(
            "Search places", ["City overview", *sites],
            help="Type a landmark or lake name to zoom to its location.",
        )
        opacity = c.slider("Layer opacity", 10, 90, 55, step=5)
        pins = st.toggle("Show site pins", value=True)
    theme = THEMES[layer]
    selected = sites.get(place)

    map_column, details = st.columns([2.7, 1], gap="medium")
    with map_column:
        kwargs = {"location": selected["point"], "zoom_start": 14} if selected else {}
        map_view = make_map(basemap="street", prefer_canvas=False, **kwargs)
        show_theme(map_view, layer, theme, tiles, lake_boundaries, opacity / 100)
        if pins:
            cluster = MarkerCluster(name="Places", control=False, disable_clustering_at_zoom=14).add_to(map_view)
            for name, site in sites.items():
                if name != place:
                    show_site_pin(cluster, site, tiles)
        if selected:
            show_site_pin(map_view, selected, tiles, selected=True)
        folium.LayerControl(collapsed=True).add_to(map_view)
        st_folium(map_view, use_container_width=True, height=560, returned_objects=[], key="ecosystem_map")

    with details, st.container(key="ecosystem_details"):
        if selected:
            st.markdown(f"### {selected['name']}")
            st.caption(f"{selected['kind']} · {selected['point'][0]:.4f}° N, {selected['point'][1]:.4f}° E")
            tile = containing_tile(tiles, *selected["point"])
            stats = site_stats(selected, tile)
            if stats:
                items = "".join(
                    f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
                    for label, value in stats if label != "Temperature source"
                )
                st.markdown(f'<dl class="ecosystem-profile">{items}</dl>', unsafe_allow_html=True)
                if tile.get("lst_c") is not None:
                    st.caption(f"Temperature source · {tile['heat_source']}")
            else:
                st.caption("No vegetation or heat data covers this point.")
            st.divider()
        else:
            st.caption("Search a place to zoom in, or click a map pin for its profile.")
        render_legend(layer, theme)

    with st.expander("Data sources and interpretation"):
        st.markdown(
            "- **Greenness** uses mean NDVI from the project’s Feb–Apr 2024 Sentinel-2 composite. "
            "Location profiles report tile averages. Each tile is about 2.6 km across.\n"
            "- **Heat** uses mean Landsat 8/9 surface temperature where available. Any spectral estimates "
            "are identified in the map tooltip and site profile. The change layer uses paired Landsat observations.\n"
            "- **Lakes** use the project’s Sentinel-2 waterbody and vegetation analysis. The algal "
            "screening category is based on a satellite index and needs field measurements for confirmation.\n"
            "- The searchable locations and thematic map were inspired by "
            "[IIHS’s Bengaluru ecosystem services explorer](https://gis.iihs.co.in/afd/map.html)."
        )
