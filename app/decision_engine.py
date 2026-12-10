"""Data and calculations for the Bengaluru Decision Lab."""

import csv
from dataclasses import dataclass
import json
from math import asin, ceil, cos, hypot, radians, sin, sqrt
from pathlib import Path

from matplotlib.path import Path as Polygon
import networkx as nx
import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data"
WALK_METRES_PER_MINUTE = 75
HEAT_THRESHOLD_C = 35
OBJECTIVES = {
    "Cool hot areas": "heat",
    "Prioritize underserved zones": "equity",
    "Connect canopy corridors": "corridor",
}


@dataclass(frozen=True)
class Tile:
    id: str
    west: float
    south: float
    east: float
    north: float
    ndvi: float
    temperature: float | None
    heat_source: str | None

    @property
    def center(self):
        return (self.south + self.north) / 2, (self.west + self.east) / 2

    def contains(self, lat, lon):
        return self.south < lat <= self.north and self.west <= lon < self.east


def load_tiles():
    with (DATA / "uhi_analysis.csv").open(newline="") as source:
        heat = {row["tile_id"]: row for row in csv.DictReader(source)}
    tiles = []
    with (DATA / "chip_index.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            thermal = heat.get(row["tile_id"], {})
            temperature = float(thermal.get("lst_c") or "nan")
            tiles.append(Tile(
                row["tile_id"], float(row["left"]), float(row["bottom"]),
                float(row["right"]), float(row["top"]), float(row["mean_ndvi"]),
                temperature if np.isfinite(temperature) else None, thermal.get("source"),
            ))
    return tiles


def distance_m(a, b):
    lat1, lon1 = map(radians, a)
    lat2, lon2 = map(radians, b)
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 12_742_000 * asin(sqrt(min(1, h)))


def segment_distance_m(point, start, end):
    lat, lon = point
    lon_scale = 111_195 * cos(radians(lat))
    x1, y1 = (start[0] - lon) * lon_scale, (start[1] - lat) * 111_195
    x2, y2 = (end[0] - lon) * lon_scale, (end[1] - lat) * 111_195
    dx, dy = x2 - x1, y2 - y1
    length_squared = dx * dx + dy * dy
    fraction = min(1, max(0, -(x1 * dx + y1 * dy) / length_squared)) if length_squared else 0
    return hypot(x1 + fraction * dx, y1 + fraction * dy)


def planting_candidates(tiles):
    with (DATA / "ward_equity.geojson").open() as source:
        zones = json.load(source)["features"]
    zone_polygons = [
        (feature["properties"], [Polygon(ring) for ring in feature["geometry"]["coordinates"]])
        for feature in zones if feature["geometry"]["type"] == "Polygon"
    ]
    with (DATA / "corridor_gaps.geojson").open() as source:
        gaps = json.load(source)["features"]
    gap_lines = [
        (feature["properties"]["corridor_priority"], feature["geometry"]["coordinates"])
        for feature in gaps
    ]
    temperatures = [tile.temperature for tile in tiles if tile.temperature is not None]
    if not temperatures:
        return []
    low, high = min(temperatures), max(temperatures)
    max_priority = max((priority for priority, _ in gap_lines), default=1) or 1

    candidates = []
    for tile in tiles:
        if tile.temperature is None or tile.ndvi >= 0.30:
            continue
        lat, lon = tile.center
        ward = next(
            (props for props, rings in zone_polygons
             if rings[0].contains_point((lon, lat)) and
             all(not hole.contains_point((lon, lat)) for hole in rings[1:])),
            None,
        )
        if ward is None:
            continue
        gap_score = 0.0
        gap_distance = None
        for priority, line in gap_lines:
            distance = min(segment_distance_m(tile.center, a, b) for a, b in zip(line, line[1:]))
            gap_distance = distance if gap_distance is None else min(distance, gap_distance)
            gap_score = max(gap_score, priority / max_priority / (1 + distance / 1000))
        candidates.append({
            "tile": tile,
            "ward": ward["ward_name"],
            "park_access": ward["within_300m_pct"],
            "corridor_distance_m": gap_distance,
            "heat": (tile.temperature - low) / max(high - low, 0.01),
            "equity": 1 - ward["within_300m_pct"] / 100,
            "corridor": gap_score,
        })
    return candidates


def select_planting_plan(candidates, objective, budget_lakh, package_cost_lakh):
    ranked = sorted(
        candidates,
        key=lambda site: (-site[objective], site["tile"].ndvi, site["tile"].id),
    )
    return ranked[:budget_lakh // package_cost_lakh]


def tile_at(tiles, point):
    return next((tile for tile in tiles if tile.contains(*point)), None)


def load_prediction_mask(tile):
    mask_path = DATA / "unet_predictions" / f"{tile.id}_mask.npy"
    return np.load(mask_path, allow_pickle=False) if mask_path.is_file() else None


def pixel_coordinates(tile, mask, lat, lon):
    height, width = mask.shape
    x = min(width - 1, int(width * (lon - tile.west) / (tile.east - tile.west)))
    y = min(height - 1, int(height * (tile.north - lat) / (tile.north - tile.south)))
    return x, y


def build_walk_graph(network, tiles):
    """Weight mapped segments by distance, surface heat and nearby vegetation."""
    graph = nx.DiGraph()
    coordinates = network["nodes"]
    bounds = network["bounds"]
    covered = [
        tile for tile in tiles
        if tile.temperature is not None and tile.south < bounds[2] and
        tile.north > bounds[0] and tile.west < bounds[3] and tile.east > bounds[1]
    ]
    masks = {tile.id: load_prediction_mask(tile) for tile in covered}

    def sample(point):
        tile = tile_at(covered, point)
        if tile is None:
            return None
        mask = masks[tile.id]
        if mask is None:
            return None
        x, y = pixel_coordinates(tile, mask, *point)
        vegetation = float(mask[max(0, y - 2):y + 3, max(0, x - 2):x + 3].mean())
        return tile.temperature, vegetation

    for way, direction in network["ways"]:
        for start, end in zip(way, way[1:]):
            a, b = coordinates[start], coordinates[end]
            length = distance_m(a, b)
            if length == 0:
                continue
            count = ceil(length / 30)
            samples = []
            for index in range(count):
                fraction = (index + 0.5) / count
                samples.append(sample((
                    a[0] + (b[0] - a[0]) * fraction,
                    a[1] + (b[1] - a[1]) * fraction,
                )))
            if None in samples:
                continue
            temperatures, vegetation = np.asarray(samples).T
            minutes = length / WALK_METRES_PER_MINUTE
            edge = {
                "length": length,
                "surface_degree_minutes": float(np.mean(temperatures)) * minutes,
                "vegetation_minutes": float(np.mean(vegetation)) * minutes,
                "exposure": float(np.mean(
                    np.maximum(0, temperatures - HEAT_THRESHOLD_C) * (1 - 0.75 * vegetation)
                )) * minutes,
            }
            graph.add_node(start, point=tuple(a))
            graph.add_node(end, point=tuple(b))
            if direction != -1:
                graph.add_edge(start, end, **edge)
            if direction != 1:
                graph.add_edge(end, start, **edge)
    return graph


def summarize_route(graph, nodes):
    edges = [graph[a][b] for a, b in zip(nodes, nodes[1:])]
    distance = sum(edge["length"] for edge in edges)
    minutes = distance / WALK_METRES_PER_MINUTE
    return {
        "points": [graph.nodes[node]["point"] for node in nodes],
        "distance": distance,
        "minutes": minutes,
        "exposure": sum(edge["exposure"] for edge in edges),
        "temperature": sum(edge["surface_degree_minutes"] for edge in edges) / minutes,
        "vegetation": sum(edge["vegetation_minutes"] for edge in edges) / minutes,
    }


def compare_walks(graph, origin, school, detour_pct):
    if not graph:
        raise ValueError("There are no mapped walking streets with heat coverage.")
    start = min(graph, key=lambda node: distance_m(origin, graph.nodes[node]["point"]))
    end = min(graph, key=lambda node: distance_m(school, graph.nodes[node]["point"]))
    if max(distance_m(origin, graph.nodes[start]["point"]),
           distance_m(school, graph.nodes[end]["point"])) > 150:
        raise ValueError("Choose points within 150 m of a mapped walking street.")
    if start == end:
        raise ValueError("Choose two different points on the walking network.")
    fastest = summarize_route(graph, nx.shortest_path(graph, start, end, weight="length"))
    limit = fastest["distance"] * (1 + detour_pct / 100)
    best = fastest
    for penalty in (2, 5, 15, 40, 100, 300, 1000, 10000):
        nodes = nx.shortest_path(
            graph, start, end,
            weight=lambda _a, _b, edge: edge["length"] + penalty * edge["exposure"],
        )
        route = summarize_route(graph, nodes)
        if route["distance"] <= limit and (route["exposure"], route["distance"]) < (
            best["exposure"], best["distance"]
        ):
            best = route
    return fastest, best


def pixel_prediction(tiles, lat, lon):
    tile = tile_at(tiles, (lat, lon))
    if tile is None:
        return None
    mask = load_prediction_mask(tile)
    if mask is None:
        return None
    x, y = pixel_coordinates(tile, mask, lat, lon)
    return tile.id, x, y, "Vegetation" if mask[y, x] else "Non-vegetation"
