"""Interactive planting, walking and field verification tools."""

from datetime import date
from html import escape
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

import folium
import networkx as nx
from PIL import ExifTags, Image, ImageDraw, ImageOps, UnidentifiedImageError
import streamlit as st
from streamlit_folium import st_folium

from decision_engine import (
    DATA, HEAT_THRESHOLD_C, OBJECTIVES, WALK_METRES_PER_MINUTE, build_walk_graph,
    compare_walks, load_tiles, pixel_prediction, planting_candidates, select_planting_plan,
)


WALK_POINTS = {
    "Kasturba Road": (12.975300, 77.595800),
    "Richmond Circle": (12.964493, 77.5968024),
    "St. Mark’s Road": (12.974900, 77.601900),
}
SCHOOLS = {
    "St. Joseph’s Indian High School": (12.9707112, 77.5943443),
    "St. Joseph’s Boys’ High School": (12.9725423, 77.603720),
}
YELAHANKA_STARTS = {
    "KEB Layout": (13.125289, 77.5818014),
    "Sambhram College bus stop": (13.0883716, 77.5464663),
    "Vidyaranyapura bus terminus": (13.0838676, 77.5603008),
    "Anantapura bus stop": (13.1144955, 77.5677092),
    "Nagenahalli Gate bus stop": (13.1301805, 77.5713619),
    "CRPF bus stop": (13.123709, 77.5749817),
    "Avalahalli bus stop": (13.1350681, 77.5693282),
    "Harohalli bus stop": (13.130798, 77.5803711),
    "Ananthapura Gate bus stop": (13.114669, 77.5791251),
    "Kattigenahalli Cross": (13.1217518, 77.6257768),
    "REVA College Gate bus stop": (13.1221035, 77.630454),
    "Delhi Public School bus stop": (13.1236378, 77.6394921),
    "Dairy Circle bus stop": (13.0995253, 77.576873),
    "NES Office bus stop": (13.0977614, 77.5918215),
    "Adithi School bus stop": (13.1025258, 77.5829481),
}
YELAHANKA_CAMPUSES = {
    "BMSIT · BMS Institute of Technology & Management": (
        (13.1344751, 77.5692916),
        ("KEB Layout", "Sambhram College bus stop", "Vidyaranyapura bus terminus",
         "Anantapura bus stop", "Nagenahalli Gate bus stop", "CRPF bus stop",
         "Avalahalli bus stop", "Harohalli bus stop"),
    ),
    "Nitte Meenakshi Institute of Technology (NMIT)": (
        (13.12985, 77.58620),
        ("Harohalli bus stop", "Ananthapura Gate bus stop", "Nagenahalli Gate bus stop"),
    ),
    "REVA University": (
        (13.11728, 77.63396),
        ("REVA College Gate bus stop", "Kattigenahalli Cross", "Delhi Public School bus stop"),
    ),
    "Seshadripuram First Grade College": (
        (13.0994756, 77.5882426),
        ("Dairy Circle bus stop", "NES Office bus stop", "Adithi School bus stop"),
    ),
}
WALK_AREAS = {
    "Central Bengaluru": (
        "central_bengaluru_walk_network.json",
        WALK_POINTS,
        {name: (point, tuple(WALK_POINTS)) for name, point in SCHOOLS.items()},
    ),
    "Yelahanka & North Bengaluru": (
        "yelahanka_walk_network.json", YELAHANKA_STARTS, YELAHANKA_CAMPUSES,
    ),
}
CAMPUS_SHORT_NAMES = {
    "BMSIT · BMS Institute of Technology & Management": "BMSIT",
    "Nitte Meenakshi Institute of Technology (NMIT)": "NMIT",
}
MATCH_COLORS = {"Match": "#34d399", "Mismatch": "#fb923c", "Unclear": "#94a3b8"}


@st.cache_data
def lab_tiles():
    return load_tiles()


@st.cache_data
def lab_candidates():
    return planting_candidates(lab_tiles())


@st.cache_resource
def walk_network(path, modified_ns):
    """Cache each street extract until its modification time changes."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, build_walk_graph(data, lab_tiles())


def show_map(map_view, height=440):
    st_folium(map_view, height=height, use_container_width=True, returned_objects=[])


def render_planting(make_map):
    st.subheader("Where would you spend ₹50 lakh?")
    st.caption("Pick a goal and fund planting packages across Bengaluru’s mapping grid.")
    inputs, summary = st.columns([1, 2])
    with inputs, st.container(key="planting_controls"):
        objective = st.radio("Prioritize", list(OBJECTIVES), key="planting_objective")
        budget = st.slider("Budget (₹ lakh)", 5, 150, 50, step=5, key="planting_budget")
        with st.expander("Planting package assumptions"):
            cost = st.number_input("Cost per package (₹ lakh)", 1, 150, 10, step=1)
            trees = st.number_input("Trees per package", 10, 5000, 100, step=10)
        st.caption("One equal-cost package per selected tile. Tile centers are indicative locations for site surveys.")
    candidates = lab_candidates()
    selected = select_planting_plan(candidates, OBJECTIVES[objective], budget, cost)
    spent = len(selected) * cost

    with summary:
        a, b, c = st.columns(3)
        a.metric("Priority areas", len(selected))
        b.metric("Trees planned", f"{len(selected) * trees:,}")
        c.metric("Allocated", f"₹{spent} lakh", f"₹{budget - spent} lakh available", delta_color="off")
        map_view = make_map()
        if OBJECTIVES[objective] == "corridor":
            folium.GeoJson(
                json.loads((DATA / "corridor_gaps.geojson").read_text()),
                name="Mapped canopy gaps",
                style_function=lambda _: {"color": "#a78bfa", "weight": 3, "dashArray": "5 5"},
            ).add_to(map_view)
        for rank, site in enumerate(selected, start=1):
            tile = site["tile"]
            folium.Rectangle(
                [(tile.south, tile.west), (tile.north, tile.east)],
                color="#34d399", weight=2, fill=True, fill_opacity=0.18,
                tooltip=f"#{rank} · {site['ward']}",
            ).add_to(map_view)
            folium.CircleMarker(
                tile.center, radius=7, color="#d1fae5", fill_color="#10b981", fill_opacity=1,
                tooltip=f"#{rank} · {site['ward']} · {trees:,} proposed trees",
            ).add_to(map_view)
        folium.LayerControl().add_to(map_view)
        show_map(map_view)

    if not selected:
        st.info("Increase the budget or lower the package cost to fund a priority area.")
        return

    st.dataframe(
        [
            {
                "Rank": rank,
                "Equity zone": site["ward"],
                "Tile": site["tile"].id,
                "Goal score": round(site[OBJECTIVES[objective]] * 100),
                "Surface temp (°C)": round(site["tile"].temperature, 1),
                "Within 300 m of greenery (%)": site["park_access"],
                "Nearest canopy gap (m)": round(site["corridor_distance_m"])
                if site["corridor_distance_m"] is not None else None,
            }
            for rank, site in enumerate(selected, start=1)
        ],
        hide_index=True,
    )
    st.caption(
        "The planner ranks low-vegetation tiles by surface heat, the zone’s park-access deficit, "
        "or proximity to high-priority canopy gaps. Costs and tree counts are scenario inputs. "
        "Land access, available planting space, and park access estimates need site verification."
    )


def build_route_map(make_map, data, start, start_point, destination, fastest, cooler):
    same_route = cooler["points"] == fastest["points"]
    map_view = make_map(location=start_point, zoom_start=15, basemap="street")
    route_points = fastest["points"] + cooler["points"]
    lats, lons = zip(*route_points)
    south, north = min(lats) - 0.004, max(lats) + 0.004
    west, east = min(lons) - 0.004, max(lons) + 0.004
    nodes = data["nodes"]
    folium.GeoJson(
        {
            "type": "MultiLineString",
            "coordinates": [
                [nodes[index][::-1] for index in way]
                for way, _direction in data["ways"]
                if any(south <= nodes[index][0] <= north and west <= nodes[index][1] <= east for index in way)
            ],
        },
        name="Walking network",
        style_function=lambda _: {"color": "#94a3b8", "weight": 1, "opacity": 0.28},
    ).add_to(map_view)
    folium.PolyLine(fastest["points"], color="#fbbf24", weight=7, opacity=0.9,
                    tooltip="Fastest route" if not same_route else "Fastest and lowest-exposure route").add_to(map_view)
    if not same_route:
        folium.PolyLine(cooler["points"], color="#34d399", weight=4,
                        dash_array="7 5", tooltip="Lower-exposure route").add_to(map_view)
    folium.Marker(fastest["points"][0], tooltip=start,
                  icon=folium.Icon(color="orange", icon="play")).add_to(map_view)
    folium.Marker(fastest["points"][-1], tooltip=destination,
                  icon=folium.Icon(color="green", icon="education")).add_to(map_view)
    map_view.fit_bounds(route_points, padding=(40, 40), max_zoom=17)
    folium.LayerControl().add_to(map_view)
    return map_view


def render_walk(make_map):
    st.subheader("Coolest Walk to School or College")
    st.caption("Compare walking time and modeled heat exposure for a campus trip.")
    settings, results = st.columns([1, 2.6], gap="medium")
    with settings, st.container(key="walk_controls"):
        st.markdown("#### Plan a walk")
        area = st.selectbox(
            "Area", list(WALK_AREAS),
            index=int(st.query_params.get("area") == "yelahanka"), key="walk_area",
        )
        filename, origins, destinations = WALK_AREAS[area]
        destination = st.selectbox(
            "School or college", list(destinations),
            format_func=lambda name: CAMPUS_SHORT_NAMES.get(name, name),
            key=f"walk_destination_{area}",
        )
        destination_point, nearby_starts = destinations[destination]
        start = st.selectbox("Start point", nearby_starts)
        detour = st.slider("Maximum extra walking time (%)", 0, 60, 35, step=5, key="walk_detour")
        st.caption("Choose how much longer the lower-exposure option can take.")

    with results:
        with st.spinner("Calculating routes…"):
            network_path = DATA / filename
            data, graph = walk_network(network_path, network_path.stat().st_mtime_ns)
            try:
                fastest, cooler = compare_walks(graph, origins[start], destination_point, detour)
            except (ValueError, nx.NetworkXNoPath):
                st.warning("No connected route with heat data was found. Try another start point or school.")
                return

        improvement = 100 * (1 - cooler["exposure"] / fastest["exposure"]) if fastest["exposure"] else 0
        with st.container(key="walk_metrics"):
            a, b, c = st.columns(3)
            a.metric("Fastest walk", f"{fastest['minutes']:.1f} min")
            b.metric("Lower-exposure walk", f"{cooler['minutes']:.1f} min",
                     f"+{cooler['minutes'] - fastest['minutes']:.1f} min", delta_color="off")
            c.metric("Estimated exposure reduction", f"{improvement:.0f}%")

        same_route = cooler["points"] == fastest["points"]
        with st.container(key="walk_map_panel"):
            legend = '<li class="route-fast">Fastest walk</li><li class="route-cool">Lower exposure</li>'
            if same_route:
                legend = '<li class="route-fast">Same route for both</li>'
            st.markdown(
                f'<div class="walk-map-heading"><h4>{escape(start)} <span aria-hidden="true">→</span> '
                f'{escape(destination)}</h4><ul class="walk-legend" aria-label="Route legend">{legend}</ul></div>',
                unsafe_allow_html=True,
            )
            map_view = build_route_map(make_map, data, start, origins[start], destination, fastest, cooler)
            show_map(map_view, height=470)
        if same_route:
            st.caption("The fastest route has the lowest exposure among the alternatives found within this detour limit.")

    with st.expander("Route details and method"):
        st.dataframe(
            [
                {
                    "Route": name, "Distance (m)": round(route["distance"]),
                    "Mean mapped surface temp (°C)": round(route["temperature"], 1),
                    "Nearby predicted vegetation (%)": round(route["vegetation"] * 100),
                    "Heat exposure score": round(route["exposure"], 2),
                }
                for name, route in (("Fastest", fastest), ("Lower exposure", cooler))
            ],
            hide_index=True,
        )
        st.caption(
            f"Walking time assumes {WALK_METRES_PER_MINUTE / 1000 * 60:.1f} km/h. The exposure score sums "
            f"walking minutes × mapped surface heat above {HEAT_THRESHOLD_C}°C, downweighted by "
            "predicted vegetation in a 5×5-pixel window. This is a relative proxy based on historical imagery. "
            "Routes connect nearby mapped streets by the selected stops and campuses. "
            "[© OpenStreetMap contributors · ODbL 1.0](https://www.openstreetmap.org/copyright)."
        )


def prepare_photo(raw):
    """Read GPS, then return a display copy stripped of camera metadata."""
    with Image.open(io.BytesIO(raw)) as image:
        if image.width * image.height > 40_000_000:
            raise ValueError("Use an image under 40 megapixels.")
        gps = image.getexif().get_ifd(ExifTags.IFD.GPSInfo)
        coordinates = []
        for key, ref_key, positive, negative in ((2, 1, "N", "S"), (4, 3, "E", "W")):
            try:
                degrees, minutes, seconds = map(float, gps[key])
                ref = gps[ref_key]
                if ref not in (positive, negative):
                    break
                value = degrees + minutes / 60 + seconds / 3600
                coordinates.append(-value if ref == negative else value)
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                break
        display = ImageOps.exif_transpose(image).convert("RGB")
        display.thumbnail((1600, 1600))
        buffer = io.BytesIO()
        display.save(buffer, format="JPEG", quality=85, optimize=True)
        return buffer.getvalue(), coordinates if len(coordinates) == 2 else None


def satellite_crop(tile_id, x, y):
    image_path = DATA.parent / "assets" / "tiles" / f"{tile_id}.png"
    with Image.open(image_path) as image:
        detail = image.crop((max(0, x - 22), max(0, y - 22),
                             min(image.width, x + 23), min(image.height, y + 23))).convert("RGB")
    detail = detail.resize((detail.width * 8, detail.height * 8), Image.Resampling.NEAREST)
    x = min(22, x) * 8
    y = min(22, y) * 8
    draw = ImageDraw.Draw(detail)
    draw.rectangle((x, y, x + 7, y + 7), outline="#fbbf24", width=2)
    return detail


def evidence_archive(observations):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        manifest = []
        for index, observation in enumerate(observations, start=1):
            filename = f"observation-{index:02d}.jpg"
            archive.writestr(filename, observation["photo"])
            properties = {key: value for key, value in observation.items() if key != "photo"}
            manifest.append({**properties, "photo_file": filename})
        archive.writestr("observations.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    return buffer.getvalue()


def render_evidence(make_map):
    st.subheader("Satellite vs. Street")
    st.caption("Add a field photo and compare its vegetation label with the binary U-Net prediction at the same 10 m pixel.")
    observations = st.session_state.setdefault("field_observations", [])
    photo = st.file_uploader("Field photo (JPG or PNG)", type=["jpg", "jpeg", "png"])
    if photo:
        try:
            if photo.size > 10_000_000:
                raise ValueError("Use an image smaller than 10 MB.")
            display, gps = prepare_photo(photo.getvalue())
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            st.error("Upload a valid JPG or PNG under 10 MB and 40 megapixels.")
        else:
            st.caption("Camera coordinates detected. Adjust them if the photographed point is elsewhere." if gps else
                       "Enter the photographed ground point in decimal degrees.")
            with st.form(f"field_observation_{photo.file_id}"):
                a, b, c = st.columns(3)
                lat_text = a.text_input("Latitude", value=f"{gps[0]:.6f}" if gps else "")
                lon_text = b.text_input("Longitude", value=f"{gps[1]:.6f}" if gps else "")
                observed_on = c.date_input("Photo date", value=None, max_value=date.today())
                observed = st.radio(
                    "What covers the ground at this point?",
                    ["Vegetation", "Non-vegetation", "Unclear"], horizontal=True, index=None,
                )
                submit = st.form_submit_button("Compare and add to map")
            if submit:
                try:
                    lat, lon = float(lat_text), float(lon_text)
                except ValueError:
                    st.error("Enter decimal latitude and longitude.")
                else:
                    prediction = pixel_prediction(lab_tiles(), lat, lon)
                    if not prediction:
                        st.error("Choose a point inside the Bengaluru prediction area.")
                    elif observed_on is None or observed is None:
                        st.error("Enter the photo date and select what you observed.")
                    else:
                        tile_id, x, y, predicted = prediction
                        comparison = observed if observed == "Unclear" else (
                            "Match" if observed == predicted else "Mismatch"
                        )
                        record = {
                            "photo": display, "latitude": lat, "longitude": lon,
                            "date": observed_on.isoformat(), "tile": tile_id, "x": x, "y": y,
                            "observed": observed, "prediction": predicted, "comparison": comparison,
                        }
                        if record not in observations:
                            observations.append(record)
    if not observations:
        st.info("Add a site photo to reveal the satellite pixel, prediction, and comparison map.")
        return

    a, b, c = st.columns(3)
    for column, label in zip((a, b, c), MATCH_COLORS):
        column.metric(label, sum(observation["comparison"] == label for observation in observations))
    selected = st.selectbox(
        "Show field observation", range(len(observations) - 1, -1, -1),
        format_func=lambda i: f"Site {i + 1} · {observations[i]['comparison']} · {observations[i]['date']}",
    )
    item = observations[selected]
    a, b, c = st.columns([1, 1, 1.3])
    with a:
        st.image(item["photo"], caption=f"Field photo · {item['date']} · {item['observed']}")
    with b:
        st.image(satellite_crop(item["tile"], item["x"], item["y"]),
                 caption=f"Sentinel-2, Feb–Apr 2024 · Predicted {item['prediction'].lower()}")
    with c:
        map_view = make_map(location=(item["latitude"], item["longitude"]), zoom_start=14)
        for index, observation in enumerate(observations, start=1):
            color = MATCH_COLORS[observation["comparison"]]
            folium.CircleMarker(
                (observation["latitude"], observation["longitude"]),
                radius=10 if index - 1 == selected else 6,
                color=color, fill=True, fill_opacity=0.9,
                tooltip=f"Site {index} · {observation['comparison']}",
            ).add_to(map_view)
        folium.LayerControl().add_to(map_view)
        show_map(map_view, height=280)
    st.caption(
        "A mismatch can reflect differences between the photo date and satellite imagery, "
        "imprecise coordinates, mixed land cover, or model error."
    )
    st.download_button("Download field observations (ZIP)", evidence_archive(observations),
                       "bengaluru-field-observations.zip", "application/zip")
