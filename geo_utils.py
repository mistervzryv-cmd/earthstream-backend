"""Geospatial projection, slippy-tile math, spline smoothing, and geometry helpers.

Coordinate convention shared with Roblox Luau (GeoMath.lua):
- +X = East (meters)
- +Y = Up / Elevation (meters)
- +Z = South (meters), so -Z = North
This matches Roblox's right-handed Y-up world space without mirroring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


EARTH_RADIUS_M = 6378137.0
EARTH_CIRCUMFERENCE_M = 2.0 * math.pi * EARTH_RADIUS_M


@dataclass(frozen=True)
class TileBounds:
    zoom: int
    x: int
    y: int
    north: float
    south: float
    west: float
    east: float
    center_lat: float
    center_lon: float
    size_m: float


def latlon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    """Convert WGS84 (lat, lon) to Web Mercator slippy tile (x, y) at zoom."""
    lat_clamped = max(-85.05112878, min(85.05112878, lat))
    n = 1 << zoom
    x = int(math.floor((lon + 180.0) / 360.0 * n))
    lat_rad = math.radians(lat_clamped)
    y = int(
        math.floor(
            (1.0 - math.log(math.tan(lat_rad) + (1.0 / math.cos(lat_rad))) / math.pi)
            / 2.0
            * n
        )
    )
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def tile_to_bounds(x: int, y: int, zoom: int) -> TileBounds:
    """Return WGS84 bounding box, center, and physical metric width of slippy tile."""
    n = 1 << zoom
    west = x / n * 360.0 - 180.0
    east = (x + 1) / n * 360.0 - 180.0

    def tile_y_to_lat(ty: float) -> float:
        lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ty / n)))
        return math.degrees(lat_rad)

    north = tile_y_to_lat(y)
    south = tile_y_to_lat(y + 1)
    center_lat = (north + south) * 0.5
    center_lon = (west + east) * 0.5

    # Exact physical ground span at the tile center latitude
    size_m = EARTH_CIRCUMFERENCE_M * math.cos(math.radians(center_lat)) / n

    return TileBounds(
        zoom=zoom,
        x=x,
        y=y,
        north=north,
        south=south,
        west=west,
        east=east,
        center_lat=center_lat,
        center_lon=center_lon,
        size_m=round(size_m, 2),
    )


def latlon_to_local_xz(
    lat: float, lon: float, origin_lat: float, origin_lon: float
) -> tuple[float, float]:
    """Project WGS84 (lat, lon) into local tangent-plane meters (x=East, z=South)."""
    cos_lat = math.cos(math.radians(origin_lat))
    x_east = math.radians(lon - origin_lon) * EARTH_RADIUS_M * cos_lat
    z_south = -math.radians(lat - origin_lat) * EARTH_RADIUS_M
    return round(x_east, 2), round(z_south, 2)


def local_xz_to_latlon(
    x_east: float, z_south: float, origin_lat: float, origin_lon: float
) -> tuple[float, float]:
    """Inverse local tangent-plane meters (x=East, z=South) to WGS84 (lat, lon)."""
    cos_lat = max(1e-6, math.cos(math.radians(origin_lat)))
    lat = origin_lat - math.degrees(z_south / EARTH_RADIUS_M)
    lon = origin_lon + math.degrees(x_east / (EARTH_RADIUS_M * cos_lat))
    return round(lat, 6), round(lon, 6)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers."""
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat * 0.5) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon * 0.5) ** 2
    )
    return 2.0 * (EARTH_RADIUS_M / 1000.0) * math.asin(min(1.0, math.sqrt(a)))


def polygon_signed_area(poly: Sequence[Sequence[float]]) -> float:
    """Signed area of a 2D polygon in square meters (Shoelace formula)."""
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, z1 = poly[i][0], poly[i][1]
        x2, z2 = poly[(i + 1) % n][0], poly[(i + 1) % n][1]
        area += x1 * z2 - x2 * z1
    return area * 0.5


def ensure_ccw(poly: list[list[float]]) -> list[list[float]]:
    """Ensure consistent polygon winding and remove duplicate closing vertex."""
    cleaned = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in poly]
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    if len(cleaned) >= 3 and polygon_signed_area(cleaned) < 0:
        cleaned.reverse()
    return cleaned


def polygon_centroid(poly: Sequence[Sequence[float]]) -> tuple[float, float]:
    """Compute centroid of a 2D polygon."""
    if not poly:
        return 0.0, 0.0
    cx = sum(p[0] for p in poly) / len(poly)
    cz = sum(p[1] for p in poly) / len(poly)
    return cx, cz


def simplify_polyline(points: list[list[float]], tolerance_m: float = 0.75) -> list[list[float]]:
    """Ramer-Douglas-Peucker simplification for 2D polylines to shrink JSON size."""
    if len(points) <= 2 or tolerance_m <= 0:
        return points

    def perp_dist(pt: list[float], a: list[float], b: list[float]) -> float:
        dx = b[0] - a[0]
        dz = b[1] - a[1]
        len_sq = dx * dx + dz * dz
        if len_sq < 1e-9:
            return math.hypot(pt[0] - a[0], pt[1] - a[1])
        t = max(0.0, min(1.0, ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dz) / len_sq))
        proj_x = a[0] + t * dx
        proj_z = a[1] + t * dz
        return math.hypot(pt[0] - proj_x, pt[1] - proj_z)

    max_dist = 0.0
    max_idx = 0
    for i in range(1, len(points) - 1):
        d = perp_dist(points[i], points[0], points[-1])
        if d > max_dist:
            max_dist = d
            max_idx = i

    if max_dist > tolerance_m:
        left = simplify_polyline(points[: max_idx + 1], tolerance_m)
        right = simplify_polyline(points[max_idx:], tolerance_m)
        return left[:-1] + right
    return [points[0], points[-1]]


def catmull_rom_smooth(
    points: list[list[float]], subdivisions: int = 3, max_segment_m: float = 18.0
) -> list[list[float]]:
    """Smooth road polylines with centripetal Catmull-Rom splines.

    Produces curved, continuous road vertices instead of jagged straight segments.
    """
    n = len(points)
    if n <= 2:
        # Subdivide long straight segments so terrain elevation snapping stays smooth
        if n == 2:
            a, b = points[0], points[1]
            dist = math.hypot(b[0] - a[0], b[1] - a[1])
            steps = max(1, int(math.ceil(dist / max_segment_m)))
            return [
                [
                    round(a[0] + (b[0] - a[0]) * (i / steps), 2),
                    round(a[1] + (b[1] - a[1]) * (i / steps), 2),
                ]
                for i in range(steps + 1)
            ]
        return points

    out: list[list[float]] = []
    for i in range(n - 1):
        p0 = points[max(0, i - 1)]
        p1 = points[i]
        p2 = points[i + 1]
        p3 = points[min(n - 1, i + 2)]

        seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        # Adapt subdivisions to segment length so payload stays compact
        steps = max(subdivisions if seg_len > 6.0 else 1, int(math.ceil(seg_len / max_segment_m)))
        steps = min(steps, 6)

        for s in range(steps):
            t = s / steps
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            z = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append([round(x, 2), round(z, 2)])
    out.append([round(points[-1][0], 2), round(points[-1][1], 2)])
    return out


def sample_elevation_bilinear(
    heights: Sequence[Sequence[float]],
    x: float,
    z: float,
    min_x: float,
    max_x: float,
    min_z: float,
    max_z: float,
) -> float:
    """Bilinearly interpolate elevation (meters) from an ElevationGrid at local (x, z)."""
    rows = len(heights)
    cols = len(heights[0]) if rows else 0
    if rows == 0 or cols == 0:
        return 0.0

    u = (x - min_x) / max(1e-6, (max_x - min_x))
    v = (z - min_z) / max(1e-6, (max_z - min_z))
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))

    fc = u * (cols - 1)
    fr = v * (rows - 1)
    c0 = min(cols - 2, int(math.floor(fc)))
    r0 = min(rows - 2, int(math.floor(fr)))
    dc = fc - c0
    dr = fr - r0

    h00 = heights[r0][c0]
    h10 = heights[r0][c0 + 1]
    h01 = heights[r0 + 1][c0]
    h11 = heights[r0 + 1][c0 + 1]

    top = h00 * (1.0 - dc) + h10 * dc
    bot = h01 * (1.0 - dc) + h11 * dc
    return round(top * (1.0 - dr) + bot * dr, 2)
