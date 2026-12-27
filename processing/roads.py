"""Road spline smoothing, lane/width normalization, elevation snapping, and intersection detection."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from config import settings
from geo_utils import (
    catmull_rom_smooth,
    sample_elevation_bilinear,
    simplify_polyline,
)
from models import ElevationGrid, IntersectionNode, LODLevel, RoadFeature


# Realistic highway defaults: (lanes, width_m)
HIGHWAY_DEFAULTS: dict[str, tuple[int, float]] = {
    "motorway": (6, 22.0),
    "trunk": (4, 15.0),
    "primary": (4, 13.5),
    "secondary": (2, 9.5),
    "tertiary": (2, 8.0),
    "residential": (2, 6.8),
    "unclassified": (2, 6.2),
    "living_street": (1, 5.2),
    "service": (1, 4.5),
    "pedestrian": (1, 4.0),
    "footway": (1, 2.6),
    "path": (1, 2.0),
    "track": (1, 3.5),
}


def _parse_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        iv = int(round(float(str(val).split(";")[0].strip())))
        return iv if iv > 0 else None
    except ValueError:
        return None


def _parse_width(val: Any) -> float | None:
    if val is None:
        return None
    try:
        w = float(str(val).lower().replace("m", "").strip())
        return w if 1.5 <= w <= 45.0 else None
    except ValueError:
        return None


def _clip_polyline_to_grid(
    pts: list[list[float]], min_x: float, max_x: float, min_z: float, max_z: float
) -> list[list[list[float]]]:
    """Split & clip a 2D polyline to the tile bounding box so roads never overhang into adjacent tiles."""
    pad = 8.0
    lo_x, hi_x = min_x - pad, max_x + pad
    lo_z, hi_z = min_z - pad, max_z + pad

    def inside(p: list[float]) -> bool:
        return lo_x <= p[0] <= hi_x and lo_z <= p[1] <= hi_z

    segments: list[list[list[float]]] = []
    current: list[list[float]] = []

    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        a_in, b_in = inside(a), inside(b)
        # Liang-Barsky clip for segment AB against [lo_x, hi_x] x [lo_z, hi_z]
        dx, dz = b[0] - a[0], b[1] - a[1]
        t0, t1 = 0.0, 1.0
        clipped_out = False
        for p_val, q_val in (
            (-dx, a[0] - lo_x),
            (dx, hi_x - a[0]),
            (-dz, a[1] - lo_z),
            (dz, hi_z - a[1]),
        ):
            if abs(p_val) < 1e-9:
                if q_val < 0:
                    clipped_out = True
                    break
            else:
                r = q_val / p_val
                if p_val < 0:
                    if r > t1:
                        clipped_out = True
                        break
                    t0 = max(t0, r)
                else:
                    if r < t0:
                        clipped_out = True
                        break
                    t1 = min(t1, r)
        if clipped_out or t1 <= t0:
            if len(current) >= 2:
                segments.append(current)
            current = []
            continue

        ca = [round(a[0] + t0 * dx, 2), round(a[1] + t0 * dz, 2)]
        cb = [round(a[0] + t1 * dx, 2), round(a[1] + t1 * dz, 2)]
        if not current:
            current = [ca, cb]
        else:
            if not a_in:
                if len(current) >= 2:
                    segments.append(current)
                current = [ca, cb]
            else:
                current.append(cb)
        if not b_in and len(current) >= 2:
            segments.append(current)
            current = []

    if len(current) >= 2:
        segments.append(current)
    return segments


def process_roads(
    raw_roads: list[dict[str, Any]],
    grid: ElevationGrid,
    lod: LODLevel = "high",
) -> list[RoadFeature]:
    """Smooth road polylines with Catmull-Rom splines, detect intersections, and snap to terrain."""
    # First pass: quantize vertices to 2.5m grid cells to detect road intersections (degree >= 3)
    node_degree: dict[tuple[int, int], int] = defaultdict(int)
    node_width: dict[tuple[int, int], float] = defaultdict(float)
    node_pos: dict[tuple[int, int], list[float]] = {}

    filtered_raw: list[dict[str, Any]] = []
    for raw in raw_roads:
        highway = str(raw.get("highway", "residential")).lower()
        if lod == "low" and highway not in settings.max_roads_low_types:
            continue
        if lod == "medium" and highway in ("footway", "path"):
            continue
        pts = raw.get("points", [])
        if len(pts) < 2:
            continue

        default_lanes, default_width = HIGHWAY_DEFAULTS.get(highway, (2, 7.0))
        lanes = _parse_int(raw.get("lanes")) or default_lanes
        width_m = _parse_width(raw.get("width_m")) or max(default_width, lanes * 3.35)
        raw_copy = dict(raw)
        raw_copy["_lanes"] = lanes
        raw_copy["_width_m"] = round(width_m, 2)
        filtered_raw.append(raw_copy)

        for idx, pt in enumerate(pts):
            key = (int(round(pt[0] / 2.5)), int(round(pt[1] / 2.5)))
            # Interior vertices contribute 2 incident edges; endpoints contribute 1
            inc = 1 if (idx == 0 or idx == len(pts) - 1) else 2
            node_degree[key] += inc
            node_width[key] = max(node_width[key], width_m)
            node_pos[key] = [float(pt[0]), float(pt[1])]

    # Identify intersection nodes (degree >= 3)
    intersection_map: dict[tuple[int, int], IntersectionNode] = {}
    for key, deg in node_degree.items():
        if deg >= 3:
            ix, iz = node_pos[key]
            iy = sample_elevation_bilinear(
                grid.heights, ix, iz, grid.min_x, grid.max_x, grid.min_z, grid.max_z
            )
            intersection_map[key] = IntersectionNode(
                x=round(ix, 2),
                z=round(iz, 2),
                y=iy,
                radius_m=round(node_width[key] * 0.68, 2),
                degree=deg,
            )

    # Second pass: simplify -> Catmull-Rom smooth -> sample terrain elevation
    tolerance = 0.5 if lod == "high" else 1.2 if lod == "medium" else 3.0
    subdiv = 3 if lod == "high" else 2 if lod == "medium" else 1
    max_seg = 16.0 if lod == "high" else 24.0 if lod == "medium" else 42.0

    emitted_intersections: set[tuple[int, int]] = set()
    results: list[RoadFeature] = []

    for idx, raw in enumerate(filtered_raw):
        pts_2d = [[float(p[0]), float(p[1])] for p in raw["points"]]
        simplified = simplify_polyline(pts_2d, tolerance_m=tolerance)
        smoothed = catmull_rom_smooth(simplified, subdivisions=subdiv, max_segment_m=max_seg)
        clipped_parts = _clip_polyline_to_grid(
            smoothed, grid.min_x, grid.max_x, grid.min_z, grid.max_z
        )
        if not clipped_parts:
            continue

        for part_i, part_pts in enumerate(clipped_parts):
            pts_3d: list[list[float]] = []
            for p in part_pts:
                elev = sample_elevation_bilinear(
                    grid.heights, p[0], p[1], grid.min_x, grid.max_x, grid.min_z, grid.max_z
                )
                if raw.get("bridge"):
                    elev += 3.5
                pts_3d.append([round(p[0], 2), round(p[1], 2), round(elev, 2)])

            # Attach intersection metadata once per intersection cell inside tile bounds
            road_intersections: list[IntersectionNode] = []
            if part_i == 0:
                for pt in pts_2d:
                    if not (grid.min_x <= pt[0] <= grid.max_x and grid.min_z <= pt[1] <= grid.max_z):
                        continue
                    key = (int(round(pt[0] / 2.5)), int(round(pt[1] / 2.5)))
                    if key in intersection_map and key not in emitted_intersections:
                        road_intersections.append(intersection_map[key])
                        emitted_intersections.add(key)

            results.append(
                RoadFeature(
                    id=f"{raw.get('id', f'road_{idx}')}" if part_i == 0 else f"{raw.get('id', f'road_{idx}')}_p{part_i}",
                    name=str(raw.get("name", "")),
                    highway=str(raw.get("highway", "residential")),
                    lanes=int(raw["_lanes"]),
                    width_m=float(raw["_width_m"]),
                    oneway=bool(raw.get("oneway", False)),
                    bridge=bool(raw.get("bridge", False)),
                    points=pts_3d,
                    intersections=road_intersections,
                )
            )

    # Cap ultra-dense downtown micro-alleys for fast Roblox streaming while keeping all major arteries
    road_cap = 180 if lod == "high" else 110 if lod == "medium" else 45
    if len(results) > road_cap:
        priority = {
            "motorway": 10, "trunk": 9, "primary": 8, "secondary": 7,
            "tertiary": 6, "residential": 5, "unclassified": 4,
            "living_street": 3, "pedestrian": 2, "service": 1,
        }
        results.sort(key=lambda r: (priority.get(r.highway, 0), r.width_m, len(r.points)), reverse=True)
        results = results[:road_cap]

    return results
