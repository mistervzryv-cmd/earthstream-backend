"""Dedicated fast 2D full-Earth vector map tile & viewport compositor.

Fetches live OpenFreeMap / OpenMapTiles vector tiles at ANY zoom level (z=1..14)
across the entire globe, decomposes land / ocean / inland sea / island topology
cleanly with Shapely, extracts simplified green parks, urban landuse, roads,
country borders, and place labels, and caches aggressively in SQLite by (z, x, y).

Coordinate convention per tile:
  Integer grid [0..1000] x [0..1000] inside Web Mercator slippy tile (z, x, y),
  where u=0 is West, u=1000 is East, v=0 is North, v=1000 is South.
"""

from __future__ import annotations

import asyncio
import gzip
import logging
import math
from collections import OrderedDict
from io import BytesIO
from typing import Any

import httpx
import numpy as np
from PIL import Image
from shapely.geometry import LineString, Point, Polygon, box as shapely_box
from shapely.ops import unary_union

from cache import TileCache
from config import settings
from data_sources.landcover_climate import classify_koppen_climate
from data_sources.osm import _get_openfreemap_tile_template

logger = logging.getLogger(__name__)

_TILE_MEM_CACHE: OrderedDict[tuple[int, int, int], dict[str, Any]] = OrderedDict()
_TILE_MEM_MAX = 256
_TILE_BOX = shapely_box(0.0, 0.0, 1000.0, 1000.0)


def latlon_to_mercator01(lat: float, lon: float) -> tuple[float, float]:
    lat_c = max(-85.0511, min(85.0511, lat))
    rad = math.radians(lat_c)
    mx = (lon + 180.0) / 360.0
    my = 0.5 - math.log(math.tan(math.pi * 0.25 + rad * 0.5)) / (2.0 * math.pi)
    return mx, my


def mercator01_to_latlon(mx: float, my: float) -> tuple[float, float]:
    lon = mx * 360.0 - 180.0
    n = math.pi - 2.0 * math.pi * max(0.0, min(1.0, my))
    lat = math.degrees(math.atan(math.sinh(n)))
    return lat, lon


def _ring_to_ints(coords: Any) -> list[list[int]]:
    pts: list[list[int]] = []
    for p in coords:
        u = int(round(max(0.0, min(1000.0, p[0]))))
        v = int(round(max(0.0, min(1000.0, p[1]))))
        if not pts or pts[-1][0] != u or pts[-1][1] != v:
            pts.append([u, v])
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts.pop()
    return pts


def _extract_polygons(geom: Any) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    gt = geom.geom_type
    if gt == "Polygon":
        return [geom]
    if gt in ("MultiPolygon", "GeometryCollection"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _extract_lines(geom: Any) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    gt = geom.geom_type
    if gt == "LineString":
        return [geom]
    if gt in ("MultiLineString", "GeometryCollection"):
        out: list[LineString] = []
        for g in geom.geoms:
            out.extend(_extract_lines(g))
        return out
    return []


def _road_tier_for_class(tclass: str, zoom: int) -> int:
    c = tclass.lower()
    if c in ("motorway", "trunk", "primary", "motorway_link", "trunk_link"):
        return 3
    if c in ("secondary", "tertiary"):
        return 2 if zoom >= 8 else 0
    if c in ("minor", "residential", "unclassified", "living_street", "service"):
        return 1 if zoom >= 12 else 0
    return 0


def _compute_relief_cells(
    terrarium_bytes: bytes | None,
    z: int,
    tx: int,
    ty: int,
    land_geom: Any,
) -> tuple[int, list[list[int]]]:
    """Compute a compact 10x10 shaded-relief hypsometric RGB grid from Mapzen Terrarium PNG."""
    grid_n = 10
    if not terrarium_bytes or land_geom is None or land_geom.is_empty:
        return grid_n, []

    try:
        img = Image.open(BytesIO(terrarium_bytes)).convert("RGB")
        # Sample to (grid_n + 2) so central-difference hillshade has clean borders
        sample_n = grid_n + 2
        arr = np.asarray(img.resize((sample_n, sample_n), Image.Resampling.BILINEAR), dtype=np.float32)
        elev = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
    except Exception:
        return grid_n, []

    n_tiles = 1 << z
    center_lat, center_lon = mercator01_to_latlon((tx + 0.5) / n_tiles, (ty + 0.5) / n_tiles)
    climate = classify_koppen_climate(center_lat, center_lon)
    arid = float(climate.arid_factor)

    # Pixel spacing in meters for realistic NW directional hillshading across zooms
    cos_lat = max(0.2, math.cos(math.radians(max(-80.0, min(80.0, center_lat)))))
    cell_m = max(18.0, (40075016.686 * cos_lat) / (n_tiles * grid_n))
    z_exag = 6.5 if z <= 6 else (4.2 if z <= 10 else 2.6)

    # Sun from NW (azimuth 315 deg, altitude 45 deg)
    sx, sy, sz = -0.5, -0.5, 0.7071
    step_u = 1000.0 / grid_n
    cells: list[list[int]] = []

    for r in range(grid_n):
        v_center = (r + 0.5) * step_u
        for c in range(grid_n):
            u_center = (c + 0.5) * step_u
            if not land_geom.contains(Point(u_center, v_center)):
                continue

            e = float(elev[r + 1, c + 1])
            dz_dx = float(elev[r + 1, c + 2] - elev[r + 1, c]) / (2.0 * cell_m) * z_exag
            dz_dy = float(elev[r + 2, c + 1] - elev[r, c + 1]) / (2.0 * cell_m) * z_exag
            nx, ny, nz = -dz_dx, -dz_dy, 1.0
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            shade = max(0.0, (nx * sx + ny * sy + nz * sz) / nlen)
            # Subtle rich hillshade modulation (0.72 dark slopes -> 1.22 sunlit ridges)
            illum = 0.72 + shade * 0.52

            # Hypsometric atlas color ramp (green lowlands -> semi-arid tan/beige -> brown highlands -> snow peaks)
            if e < 80.0:
                t = max(0.0, min(1.0, (e + 30.0) / 110.0))
                # Humid lowland green vs semi-arid coastal beige (e.g. Baku / Absheron / Caspian coast)
                r_hum, g_hum, b_hum = 122.0 + 28.0 * t, 170.0 + 16.0 * t, 108.0 + 10.0 * t
                r_ard, g_ard, b_ard = 204.0 + 14.0 * t, 188.0 + 8.0 * t, 146.0 + 6.0 * t
                br = r_hum * (1.0 - arid) + r_ard * arid
                bg = g_hum * (1.0 - arid) + g_ard * arid
                bb = b_hum * (1.0 - arid) + b_ard * arid
            elif e < 450.0:
                t = (e - 80.0) / 370.0
                r_low = 150.0 * (1.0 - arid) + 218.0 * arid
                g_low = 186.0 * (1.0 - arid) + 196.0 * arid
                b_low = 118.0 * (1.0 - arid) + 152.0 * arid
                br = r_low + (196.0 - r_low) * t
                bg = g_low + (176.0 - g_low) * t
                bb = b_low + (132.0 - b_low) * t
            elif e < 1400.0:
                t = (e - 450.0) / 950.0
                br = 196.0 + (162.0 - 196.0) * t
                bg = 176.0 + (136.0 - 176.0) * t
                bb = 132.0 + (104.0 - 132.0) * t
            elif e < 2600.0:
                t = (e - 1400.0) / 1200.0
                br = 162.0 + (146.0 - 162.0) * t
                bg = 136.0 + (134.0 - 136.0) * t
                bb = 104.0 + (128.0 - 104.0) * t
            else:
                t = min(1.0, (e - 2600.0) / 1200.0)
                br = 192.0 + (242.0 - 192.0) * t
                bg = 194.0 + (245.0 - 194.0) * t
                bb = 200.0 + (250.0 - 200.0) * t

            rr = int(max(0, min(255, round(br * illum))))
            gg = int(max(0, min(255, round(bg * illum))))
            bb_i = int(max(0, min(255, round(bb * illum))))
            cells.append([c, r, rr, gg, bb_i])

    return grid_n, cells


def _decode_and_build_2d_tile(
    z: int, tx: int, ty: int, raw_bytes: bytes, terrarium_bytes: bytes | None = None
) -> dict[str, Any]:
    """Decode one OpenFreeMap MVT tile into a compact, topologically exact 2D map payload."""
    import mapbox_vector_tile  # type: ignore

    if raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)
    decoded = mapbox_vector_tile.decode(raw_bytes)

    def make_proj(extent: float):
        scale = 1000.0 / max(1.0, extent)
        return lambda px, py: (px * scale, (extent - py) * scale)

    simp_tol = 6.0 if z <= 5 else (4.5 if z <= 9 else (3.5 if z <= 12 else 2.5))
    min_poly_area = 90.0 if z <= 6 else (45.0 if z <= 11 else 22.0)

    # 1. Exact Land / Ocean / Inland-Sea / Island decomposition via Shapely
    water_polys_raw: list[Polygon] = []
    water_layer = decoded.get("water") or {}
    w_proj = make_proj(float(water_layer.get("extent", 4096)))
    for feat in water_layer.get("features") or []:
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        polys = (
            [geom.get("coordinates", [])]
            if gtype == "Polygon"
            else geom.get("coordinates", [])
            if gtype == "MultiPolygon"
            else []
        )
        for rings in polys:
            if not rings or len(rings[0]) < 3:
                continue
            outer = [w_proj(p[0], p[1]) for p in rings[0]]
            holes = [[w_proj(p[0], p[1]) for p in r] for r in rings[1:] if len(r) >= 3]
            try:
                p = Polygon(outer, holes)
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty and p.area > 1.0:
                    water_polys_raw.append(p)
            except Exception:
                continue

    land_polys: list[list[list[int]]] = []
    inland_water: list[list[list[int]]] = []
    islet_land: list[list[list[int]]] = []

    land_geom: Any = _TILE_BOX
    if not water_polys_raw:
        # Pure land tile (entire 0..1000 square is solid land!)
        land_polys.append([[0, 0], [1000, 0], [1000, 1000], [0, 1000]])
    else:
        try:
            water_union = unary_union(water_polys_raw).intersection(_TILE_BOX)
            land_geom = _TILE_BOX.difference(water_union)
        except Exception:
            land_geom = _TILE_BOX

        all_land = _extract_polygons(land_geom)
        hole_polys: list[Polygon] = []
        # Pass 1: collect exterior land polygons & interior water holes (lakes, Caspian Sea, rivers)
        for lp in all_land:
            if lp.area < min_poly_area:
                continue
            lp_s = lp.simplify(simp_tol, preserve_topology=True)
            for sp in _extract_polygons(lp_s):
                if sp.area < min_poly_area:
                    continue
                for h_ring in sp.interiors:
                    hp = Polygon(h_ring)
                    if hp.area >= min_poly_area:
                        hole_polys.append(hp)
                        ring_i = _ring_to_ints(h_ring.coords)
                        if len(ring_i) >= 3:
                            inland_water.append(ring_i)

        # Pass 2: separate main landmasses from islands sitting inside an inland water hole (e.g. Gum Island!)
        for lp in all_land:
            if lp.area < min_poly_area:
                continue
            lp_s = lp.simplify(simp_tol, preserve_topology=True)
            for sp in _extract_polygons(lp_s):
                if sp.area < min_poly_area:
                    continue
                ring_i = _ring_to_ints(sp.exterior.coords)
                if len(ring_i) < 3:
                    continue
                rep = sp.representative_point()
                inside_hole = any(hp.contains(rep) for hp in hole_polys)
                if inside_hole:
                    islet_land.append(ring_i)
                else:
                    land_polys.append(ring_i)

    # 2. Parks, Forests & Green Landcover
    parks: list[list[list[int]]] = []
    for layer_name in ("landcover", "park"):
        lc_layer = decoded.get(layer_name) or {}
        lc_proj = make_proj(float(lc_layer.get("extent", 4096)))
        for feat in lc_layer.get("features") or []:
            props = feat.get("properties") or {}
            cls = str(props.get("class") or "").lower()
            sub = str(props.get("subclass") or "").lower()
            if layer_name == "landcover" and cls not in ("wood", "forest", "grass") and sub not in ("wood", "forest", "park"):
                continue
            if layer_name == "park" and cls not in ("park", "national_park", "nature_reserve", "protected_area", "garden"):
                continue
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            polys = (
                [geom.get("coordinates", [])]
                if gtype == "Polygon"
                else geom.get("coordinates", [])
                if gtype == "MultiPolygon"
                else []
            )
            for rings in polys:
                if not rings or len(rings[0]) < 3:
                    continue
                try:
                    p = Polygon([lc_proj(pt[0], pt[1]) for pt in rings[0]])
                    if not p.is_valid:
                        p = p.buffer(0)
                    clipped = p.intersection(land_geom)
                    for gp in _extract_polygons(clipped):
                        if gp.area < (180.0 if z <= 9 else 65.0):
                            continue
                        simp = gp.simplify(simp_tol + 1.0, preserve_topology=True)
                        for sp in _extract_polygons(simp):
                            ri = _ring_to_ints(sp.exterior.coords)
                            if len(ri) >= 3:
                                parks.append(ri)
                except Exception:
                    continue
            if len(parks) >= 24:
                break

    # 3. Urban Landuse shading (z >= 7 so cities stand out clearly on regional maps)
    urban: list[list[list[int]]] = []
    if z >= 7:
        lu_layer = decoded.get("landuse") or {}
        lu_proj = make_proj(float(lu_layer.get("extent", 4096)))
        for feat in lu_layer.get("features") or []:
            props = feat.get("properties") or {}
            cls = str(props.get("class") or "").lower()
            if cls not in ("residential", "commercial", "industrial", "retail", "suburb", "neighbourhood"):
                continue
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            polys = (
                [geom.get("coordinates", [])]
                if gtype == "Polygon"
                else geom.get("coordinates", [])
                if gtype == "MultiPolygon"
                else []
            )
            for rings in polys:
                if not rings or len(rings[0]) < 3:
                    continue
                try:
                    p = Polygon([lu_proj(pt[0], pt[1]) for pt in rings[0]])
                    if not p.is_valid:
                        p = p.buffer(0)
                    clipped = p.intersection(_TILE_BOX)
                    for gp in _extract_polygons(clipped):
                        if gp.area < 220.0:
                            continue
                        simp = gp.simplify(simp_tol + 2.0, preserve_topology=True)
                        for sp in _extract_polygons(simp):
                            ri = _ring_to_ints(sp.exterior.coords)
                            if len(ri) >= 3:
                                urban.append(ri)
                except Exception:
                    continue
            if len(urban) >= 18:
                break

    # 4. Building footprints (only at z == 14 street level, capped for speed)
    bldgs: list[list[list[int]]] = []
    if z >= 14:
        b_layer = decoded.get("building") or {}
        b_proj = make_proj(float(b_layer.get("extent", 4096)))
        b_candidates: list[tuple[float, list[list[int]]]] = []
        for feat in b_layer.get("features") or []:
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            polys = (
                [geom.get("coordinates", [])]
                if gtype == "Polygon"
                else geom.get("coordinates", [])
                if gtype == "MultiPolygon"
                else []
            )
            for rings in polys:
                if not rings or len(rings[0]) < 3:
                    continue
                pts = [b_proj(pt[0], pt[1]) for pt in rings[0]]
                ri = _ring_to_ints(pts)
                if len(ri) >= 3:
                    # Quick shoelace area
                    area = 0.0
                    for idx_p in range(len(ri)):
                        a, b = ri[idx_p], ri[(idx_p + 1) % len(ri)]
                        area += a[0] * b[1] - b[0] * a[1]
                    area = abs(area) * 0.5
                    if area >= 22.0:
                        b_candidates.append((area, ri))
        b_candidates.sort(key=lambda x: x[0], reverse=True)
        bldgs = [c[1] for c in b_candidates[:85]]

    # 5. Roads & Highways (scaled cleanly to zoom level)
    roads: list[dict[str, Any]] = []
    if z >= 5:
        t_layer = decoded.get("transportation") or {}
        t_proj = make_proj(float(t_layer.get("extent", 4096)))
        road_cap = 55 if z <= 9 else (95 if z <= 12 else 145)
        for feat in t_layer.get("features") or []:
            props = feat.get("properties") or {}
            tier = _road_tier_for_class(str(props.get("class") or ""), z)
            if tier == 0:
                continue
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            lines = (
                [geom.get("coordinates", [])]
                if gtype == "LineString"
                else geom.get("coordinates", [])
                if gtype == "MultiLineString"
                else []
            )
            for ln in lines:
                if len(ln) < 2:
                    continue
                try:
                    ls = LineString([t_proj(pt[0], pt[1]) for pt in ln]).intersection(_TILE_BOX)
                    for seg in _extract_lines(ls):
                        if seg.length < (18.0 if z <= 10 else 8.0):
                            continue
                        s_seg = seg.simplify(simp_tol, preserve_topology=False)
                        pts_i = _ring_to_ints(s_seg.coords)
                        if len(pts_i) >= 2:
                            roads.append({"t": tier, "p": pts_i})
                except Exception:
                    continue
            if len(roads) >= road_cap:
                break
        # Sort major highways first so render budgets always preserve main arteries
        roads.sort(key=lambda r: r["t"], reverse=True)

    # 6. Country / Admin Borders (at continental & regional zooms z <= 10)
    borders: list[list[list[int]]] = []
    if z <= 10:
        bd_layer = decoded.get("boundary") or {}
        bd_proj = make_proj(float(bd_layer.get("extent", 4096)))
        for feat in bd_layer.get("features") or []:
            props = feat.get("properties") or {}
            if int(props.get("admin_level") or 99) > 2 or props.get("maritime") == 1:
                continue
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            lines = (
                [geom.get("coordinates", [])]
                if gtype == "LineString"
                else geom.get("coordinates", [])
                if gtype == "MultiLineString"
                else []
            )
            for ln in lines:
                if len(ln) < 2:
                    continue
                try:
                    ls = LineString([bd_proj(pt[0], pt[1]) for pt in ln]).intersection(_TILE_BOX)
                    for seg in _extract_lines(ls):
                        if seg.length < 16.0:
                            continue
                        pts_i = _ring_to_ints(seg.simplify(simp_tol + 1.0, preserve_topology=False).coords)
                        if len(pts_i) >= 2:
                            borders.append(pts_i)
                except Exception:
                    continue
            if len(borders) >= 24:
                break

    # 7. Real Country / City / Town Place Labels
    labels: list[dict[str, Any]] = []
    pl_layer = decoded.get("place") or {}
    pl_proj = make_proj(float(pl_layer.get("extent", 4096)))
    n_tiles = 1 << z
    label_candidates: list[tuple[int, dict[str, Any]]] = []
    for feat in pl_layer.get("features") or []:
        props = feat.get("properties") or {}
        pclass = str(props.get("class") or "").lower()
        name = str(props.get("name:en") or props.get("name:latin") or props.get("name") or "").strip()
        if not name or len(name) > 28:
            continue
        rank_kind = (
            1 if pclass == "country"
            else 2 if pclass in ("city", "capital")
            else 3 if (pclass in ("town", "suburb") and z >= 9)
            else 0
        )
        if rank_kind == 0:
            continue
        if z <= 4 and rank_kind > 2:
            continue
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        pt = geom.get("coordinates")
        if not pt or len(pt) < 2:
            continue
        u, v = pl_proj(pt[0], pt[1])
        if not (0.0 <= u <= 1000.0 and 0.0 <= v <= 1000.0):
            continue
        mx = (tx + u / 1000.0) / n_tiles
        my = (ty + v / 1000.0) / n_tiles
        plat, plon = mercator01_to_latlon(mx, my)
        priority = rank_kind * 100 + int(props.get("rank") or 10)
        label_candidates.append(
            (priority, {"n": name, "lat": round(plat, 4), "lon": round(plon, 4), "k": rank_kind})
        )
    label_candidates.sort(key=lambda x: x[0])
    labels = [c[1] for c in label_candidates[:10]]

    relief_n, relief_cells = _compute_relief_cells(terrarium_bytes, z, tx, ty, land_geom)

    return {
        "z": z,
        "x": tx,
        "y": ty,
        "land": land_polys,
        "inlandWater": inland_water,
        "islets": islet_land,
        "reliefN": relief_n,
        "relief": relief_cells,
        "parks": parks,
        "urban": urban,
        "bldgs": bldgs,
        "roads": roads,
        "borders": borders,
        "labels": labels,
    }


async def fetch_2d_map_tile(
    z: int, tx: int, ty: int, cache: TileCache
) -> dict[str, Any]:
    """Fetch & decode one 2D global map tile (z=1..14) with memory + SQLite caching."""
    z = max(1, min(14, int(z)))
    n = 1 << z
    tx = int(tx) % n
    ty = max(0, min(n - 1, int(ty)))

    mem_key = (z, tx, ty)
    cached_mem = _TILE_MEM_CACHE.get(mem_key)
    if cached_mem is not None:
        _TILE_MEM_CACHE.move_to_end(mem_key)
        return cached_mem

    sql_key = f"map2d:v3:{z}:{tx}:{ty}"
    cached_sql = cache.get(sql_key)
    if cached_sql is not None:
        _TILE_MEM_CACHE[mem_key] = cached_sql
        if len(_TILE_MEM_CACHE) > _TILE_MEM_MAX:
            _TILE_MEM_CACHE.popitem(last=False)
        return cached_sql

    try:
        async with httpx.AsyncClient(
            timeout=settings.http_timeout_seconds, follow_redirects=True
        ) as client:
            template = await _get_openfreemap_tile_template(client)
            if not template:
                raise RuntimeError("No OpenFreeMap TileJSON template available")
            url = template.format(z=z, x=tx, y=ty)
            terr_url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{tx}/{ty}.png"

            async def _safe_get(u: str) -> httpx.Response | None:
                try:
                    return await client.get(u)
                except Exception:
                    return None

            resp, terr_resp = await asyncio.gather(_safe_get(url), _safe_get(terr_url))
            terr_bytes = (
                terr_resp.content
                if (terr_resp is not None and terr_resp.status_code == 200 and terr_resp.content)
                else None
            )

            if resp is None:
                raise RuntimeError("OpenFreeMap request returned None")

            if resp.status_code == 204 or not resp.content:
                tile_obj: dict[str, Any] = {
                    "z": z, "x": tx, "y": ty,
                    "land": [], "inlandWater": [], "islets": [],
                    "reliefN": 10, "relief": [],
                    "parks": [], "urban": [], "bldgs": [],
                    "roads": [], "borders": [], "labels": [],
                }
            elif resp.status_code == 200:
                tile_obj = await asyncio.to_thread(
                    _decode_and_build_2d_tile, z, tx, ty, resp.content, terr_bytes
                )
            else:
                logger.warning("2D MapTile HTTP %s for %s", resp.status_code, url)
                return {
                    "z": z, "x": tx, "y": ty,
                    "land": [], "inlandWater": [], "islets": [],
                    "reliefN": 10, "relief": [],
                    "parks": [], "urban": [], "bldgs": [],
                    "roads": [], "borders": [], "labels": [],
                }
    except Exception as exc:
        logger.warning("2D MapTile fetch failed for %d/%d/%d: %s", z, tx, ty, exc)
        return {
            "z": z, "x": tx, "y": ty,
            "land": [], "inlandWater": [], "islets": [],
            "reliefN": 10, "relief": [],
            "parks": [], "urban": [], "bldgs": [],
            "roads": [], "borders": [], "labels": [],
        }

    cache.set(sql_key, tile_obj)
    _TILE_MEM_CACHE[mem_key] = tile_obj
    if len(_TILE_MEM_CACHE) > _TILE_MEM_MAX:
        _TILE_MEM_CACHE.popitem(last=False)
    return tile_obj


async def fetch_2d_map_viewport(
    lat: float,
    lon: float,
    range_m: float,
    aspect: float,
    cache: TileCache,
) -> dict[str, Any]:
    """Composite all slippy tiles covering the exact visible 2D map viewport anywhere on Earth."""
    lat_c = max(-82.0, min(82.0, lat))
    cos_lat = max(0.15, math.cos(math.radians(lat_c)))
    earth_circ_m = 40075016.686 * cos_lat

    # Half-height in Web Mercator [0..1] units; half-width scales by viewport aspect ratio
    half_h_merc = max(1e-5, min(0.45, range_m / earth_circ_m))
    half_w_merc = max(1e-5, min(0.49, half_h_merc * max(0.6, min(2.4, aspect))))

    # Choose ideal zoom level so 3..5 tiles span the viewport vertically (crisp detail, fast payload)
    target_tile_span = max(half_h_merc * 0.65, half_w_merc * 0.45)
    z_ideal = int(math.floor(math.log2(max(1.0, 1.0 / max(1e-6, target_tile_span)))))
    z = max(1, min(14, z_ideal))

    n = 1 << z
    cmx, cmy = latlon_to_mercator01(lat_c, lon)

    x_min = int(math.floor((cmx - half_w_merc) * n))
    x_max = int(math.floor((cmx + half_w_merc) * n))
    y_min = max(0, int(math.floor((cmy - half_h_merc) * n)))
    y_max = min(n - 1, int(math.floor((cmy + half_h_merc) * n)))

    # Clamp grid to at most 4x4 (16 tiles) by stepping down zoom if needed
    while ((x_max - x_min + 1) * (y_max - y_min + 1) > 16) and z > 1:
        z -= 1
        n = 1 << z
        x_min = int(math.floor((cmx - half_w_merc) * n))
        x_max = int(math.floor((cmx + half_w_merc) * n))
        y_min = max(0, int(math.floor((cmy - half_h_merc) * n)))
        y_max = min(n - 1, int(math.floor((cmy + half_h_merc) * n)))

    coords: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for tx_raw in range(x_min, x_max + 1):
        tx = tx_raw % n
        for ty in range(y_min, y_max + 1):
            if (tx, ty) not in seen:
                seen.add((tx, ty))
                coords.append((tx, ty))

    tiles = await asyncio.gather(
        *(fetch_2d_map_tile(z, tx, ty, cache) for tx, ty in coords)
    )

    return {
        "zoom": z,
        "center_lat": round(lat_c, 5),
        "center_lon": round(lon, 5),
        "tile_count": len(tiles),
        "tiles": list(tiles),
    }
