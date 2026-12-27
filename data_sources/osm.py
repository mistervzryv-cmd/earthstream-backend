"""OpenStreetMap vector data fetcher via live OpenFreeMap / OpenMapTiles MVT (with Overpass fallback).

Features:
- Dynamically resolves the latest live planet tile URL from `https://tiles.openfreemap.org/planet` TileJSON.
- Caches decoded z14 parent MVT tiles in memory so adjacent z15 Roblox streaming chunks decode in <2 ms.
- Clips water & forest polygons cleanly to the z15 tile bounding box using Shapely so no feature bleeds across seams.
"""

from __future__ import annotations

import gzip
import logging
from collections import OrderedDict
from typing import Any

import httpx
from shapely.geometry import Polygon, box as shapely_box

from config import settings
from geo_utils import TileBounds, ensure_ccw, latlon_to_local_xz

logger = logging.getLogger(__name__)

_resolved_tile_template: str | None = None
_mvt_parent_cache: OrderedDict[tuple[int, int, int], dict[str, Any]] = OrderedDict()
_MVT_CACHE_MAX = 32


async def _get_openfreemap_tile_template(client: httpx.AsyncClient) -> str | None:
    """Resolve and cache the current live OpenFreeMap planet MVT template URL."""
    global _resolved_tile_template
    if _resolved_tile_template:
        return _resolved_tile_template
    try:
        resp = await client.get(settings.openfreemap_tilejson_url)
        if resp.status_code == 200:
            tj = resp.json()
            tiles = tj.get("tiles") or []
            if tiles:
                _resolved_tile_template = str(tiles[0])
                logger.info("Resolved live OpenFreeMap MVT template: %s", _resolved_tile_template)
                return _resolved_tile_template
    except Exception as exc:
        logger.warning("OpenFreeMap TileJSON discovery failed: %s", exc)
    return None


def _clip_polygon_to_tile(pts: list[list[float]], half: float) -> list[list[list[float]]]:
    """Clip a 2D local-meter polygon to [-half, +half]^2 and return simplified outer rings."""
    if len(pts) < 3:
        return []
    try:
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            return []
        clipped = poly.intersection(shapely_box(-half, -half, half, half))
        if clipped.is_empty:
            return []
        geoms = (
            [clipped]
            if clipped.geom_type == "Polygon"
            else list(clipped.geoms)
            if clipped.geom_type in ("MultiPolygon", "GeometryCollection")
            else []
        )
        out: list[list[list[float]]] = []
        for g in geoms:
            if g.geom_type != "Polygon" or g.area < 12.0:
                continue
            simp = g.simplify(1.5, preserve_topology=True)
            if simp.is_empty or simp.geom_type != "Polygon":
                continue
            ring = ensure_ccw([[p[0], p[1]] for p in simp.exterior.coords])
            if len(ring) >= 3:
                out.append(ring)
        return out
    except Exception:
        return []


async def fetch_osm_features(
    bounds: TileBounds,
) -> tuple[dict[str, list[dict[str, Any]]] | None, str]:
    """Fetch roads, water bodies, forests/parks, and fallback buildings for a tile.

    Returns (features_dict_or_None, source_label).
    """
    mvt_result = await _fetch_openfreemap_mvt(bounds)
    if mvt_result is not None:
        return mvt_result, "OSM/OpenFreeMap(LIVE)"
    ovp_result = await _fetch_overpass_fallback(bounds)
    if ovp_result is not None:
        return ovp_result, "OSM/Overpass(LIVE)"
    return None, "OSM(UNAVAILABLE)"


async def _fetch_openfreemap_mvt(bounds: TileBounds) -> dict[str, list[dict[str, Any]]] | None:
    """Fetch & decode live OpenFreeMap MVT (z<=14) and project into z15 local meter coordinates."""
    try:
        import mapbox_vector_tile  # type: ignore
    except ImportError:
        logger.warning("mapbox-vector-tile not installed; skipping OpenFreeMap MVT.")
        return None

    z = min(bounds.zoom, 14)
    scale_shift = bounds.zoom - z
    tx = bounds.x >> scale_shift
    ty = bounds.y >> scale_shift
    parent_key = (z, tx, ty)

    decoded = _mvt_parent_cache.get(parent_key)
    if decoded is not None:
        _mvt_parent_cache.move_to_end(parent_key)
    else:
        try:
            async with httpx.AsyncClient(
                timeout=settings.http_timeout_seconds, follow_redirects=True
            ) as client:
                template = await _get_openfreemap_tile_template(client)
                if not template:
                    return None
                url = template.format(z=z, x=tx, y=ty)
                resp = await client.get(url)
                if resp.status_code != 200:
                    logger.warning("OpenFreeMap MVT HTTP %s for %s", resp.status_code, url)
                    return None
                raw_bytes = resp.content
                if raw_bytes[:2] == b"\x1f\x8b":
                    raw_bytes = gzip.decompress(raw_bytes)
                decoded = mapbox_vector_tile.decode(raw_bytes)
                _mvt_parent_cache[parent_key] = decoded
                if len(_mvt_parent_cache) > _MVT_CACHE_MAX:
                    _mvt_parent_cache.popitem(last=False)
        except Exception as exc:
            logger.warning("OpenFreeMap MVT fetch failed: %s", exc)
            return None

    roads: list[dict[str, Any]] = []
    buildings: list[dict[str, Any]] = []
    forests: list[dict[str, Any]] = []
    water: list[dict[str, Any]] = []

    half = bounds.size_m * 0.5
    sub_count = 1 << scale_shift
    sub_x = bounds.x - (tx << scale_shift)
    sub_y = bounds.y - (ty << scale_shift)

    def make_projector(extent: float):
        def mvt_to_local(px: float, py: float) -> list[float]:
            # mapbox-vector-tile default: py=0 is bottom (south), py=extent is top (north)
            u_parent = px / extent
            v_parent = 1.0 - (py / extent)  # 0=north, 1=south
            u_local = u_parent * sub_count - sub_x
            v_local = v_parent * sub_count - sub_y
            x_m = (u_local - 0.5) * bounds.size_m
            z_m = (v_local - 0.5) * bounds.size_m
            return [round(x_m, 2), round(z_m, 2)]

        return mvt_to_local

    def in_tile_margin(pts: list[list[float]], margin: float = 45.0) -> bool:
        xs = [p[0] for p in pts]
        zs = [p[1] for p in pts]
        return not (
            max(xs) < -half - margin
            or min(xs) > half + margin
            or max(zs) < -half - margin
            or min(zs) > half + margin
        )

    # 1. Transportation layer -> real OSM roads (highway, lanes, bridge, oneway)
    transport = decoded.get("transportation", {})
    t_proj = make_projector(float(transport.get("extent", 4096)))
    for idx, feat in enumerate(transport.get("features", [])):
        props = feat.get("properties", {})
        tclass = str(props.get("class") or "residential").lower()
        if tclass in ("rail", "transit", "ferry", "aerialway"):
            continue
        # Map OpenMapTiles classes onto OSM highway hierarchy
        highway = {
            "motorway": "motorway",
            "trunk": "trunk",
            "primary": "primary",
            "secondary": "secondary",
            "tertiary": "tertiary",
            "minor": "residential",
            "service": "service",
            "track": "track",
            "path": "pedestrian",
            "raceway": "secondary",
        }.get(tclass, str(props.get("subclass") or tclass))

        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        lines = (
            [geom.get("coordinates", [])]
            if gtype == "LineString"
            else geom.get("coordinates", [])
            if gtype == "MultiLineString"
            else []
        )
        for line_i, line in enumerate(lines):
            pts = [t_proj(p[0], p[1]) for p in line]
            if len(pts) >= 2 and in_tile_margin(pts, margin=60.0):
                roads.append(
                    {
                        "id": f"ofm_r_{idx}_{line_i}",
                        "name": str(props.get("name", "")),
                        "highway": highway,
                        "lanes": props.get("lanes"),
                        "width_m": props.get("width"),
                        "oneway": bool(props.get("oneway", 0)),
                        "bridge": props.get("brunnel") == "bridge",
                        "points": pts,
                    }
                )

    # 2. Water layer -> real OSM seas, rivers (e.g. Thames), lakes, harbors
    water_layer = decoded.get("water", {})
    w_proj = make_projector(float(water_layer.get("extent", 4096)))
    for idx, feat in enumerate(water_layer.get("features", [])):
        props = feat.get("properties", {})
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        polys = (
            [geom.get("coordinates", [])]
            if gtype == "Polygon"
            else geom.get("coordinates", [])
            if gtype == "MultiPolygon"
            else []
        )
        wclass = str(props.get("class", "lake")).lower()
        water_type = (
            "sea"
            if wclass in ("ocean", "sea")
            else "river"
            if wclass in ("river", "canal", "stream")
            else "harbor"
            if wclass == "dock"
            else "lake"
        )
        for p_i, poly_rings in enumerate(polys):
            if not poly_rings:
                continue
            outer = [w_proj(p[0], p[1]) for p in poly_rings[0]]
            if not in_tile_margin(outer, margin=10.0):
                continue
            for clipped_ring in _clip_polygon_to_tile(outer, half):
                water.append(
                    {
                        "id": f"ofm_w_{idx}_{p_i}",
                        "name": str(props.get("name", "")),
                        "water_type": water_type,
                        "polygon": clipped_ring,
                    }
                )

    # 3. Landcover + Park layers -> real OSM woods, forests, green parks
    for layer_name in ("landcover", "park"):
        lc_layer = decoded.get(layer_name, {})
        lc_proj = make_projector(float(lc_layer.get("extent", 4096)))
        for idx, feat in enumerate(lc_layer.get("features", [])):
            props = feat.get("properties", {})
            cls = str(props.get("class", "")).lower()
            sub = str(props.get("subclass", "")).lower()
            if layer_name == "landcover" and cls not in ("wood", "forest", "grass") and sub not in ("wood", "forest", "park"):
                continue
            if layer_name == "park" and cls not in ("park", "national_park", "nature_reserve", "garden"):
                continue
            geom = feat.get("geometry", {})
            gtype = geom.get("type")
            polys = (
                [geom.get("coordinates", [])]
                if gtype == "Polygon"
                else geom.get("coordinates", [])
                if gtype == "MultiPolygon"
                else []
            )
            density = 0.80 if (cls in ("wood", "forest") or sub in ("wood", "forest")) else 0.48
            for p_i, poly_rings in enumerate(polys):
                if not poly_rings:
                    continue
                outer = [lc_proj(p[0], p[1]) for p in poly_rings[0]]
                if not in_tile_margin(outer, margin=10.0):
                    continue
                for clipped_ring in _clip_polygon_to_tile(outer, half):
                    forests.append(
                        {
                            "id": f"ofm_f_{layer_name}_{idx}_{p_i}",
                            "source": "osm_wood",
                            "density": density,
                            "polygon": clipped_ring,
                        }
                    )

    # 4. Building layer -> OSM fallback footprints (used only if Overture Maps returns none)
    bldg_layer = decoded.get("building", {})
    b_proj = make_projector(float(bldg_layer.get("extent", 4096)))
    for idx, feat in enumerate(bldg_layer.get("features", [])):
        props = feat.get("properties", {})
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        polys = (
            [geom.get("coordinates", [])]
            if gtype == "Polygon"
            else geom.get("coordinates", [])
            if gtype == "MultiPolygon"
            else []
        )
        for p_i, poly_rings in enumerate(polys):
            if not poly_rings:
                continue
            pts = [b_proj(p[0], p[1]) for p in poly_rings[0]]
            if len(pts) >= 3 and in_tile_margin(pts, margin=10.0):
                buildings.append(
                    {
                        "id": f"ofm_b_{idx}_{p_i}",
                        "name": str(props.get("name", "")),
                        "building": str(props.get("class", "yes")),
                        "building_subtype": str(props.get("subclass", "")),
                        "height": props.get("render_height") or props.get("height"),
                        "levels": props.get("building:levels") or props.get("levels"),
                        "roof_shape": str(props.get("roof_shape") or props.get("roof:shape") or ""),
                        "roof_color": str(props.get("roof_colour") or props.get("roof_color") or props.get("roof:colour") or ""),
                        "roof_material": str(props.get("roof_material") or props.get("roof:material") or ""),
                        "facade_color": str(props.get("colour") or props.get("building:colour") or ""),
                        "facade_material": str(props.get("building:material") or ""),
                        "polygon": pts,
                    }
                )

    return {
        "roads": roads,
        "buildings": buildings,
        "forests": forests,
        "water": water,
    }


async def _fetch_overpass_fallback(bounds: TileBounds) -> dict[str, list[dict[str, Any]]] | None:
    """Overpass API fallback query for roads, buildings, woods, and water."""
    bbox = f"{bounds.south:.6f},{bounds.west:.6f},{bounds.north:.6f},{bounds.east:.6f}"
    query = f"""
    [out:json][timeout:6];
    (
      way["highway"]({bbox});
      way["building"]({bbox});
      way["natural"="wood"]({bbox});
      way["landuse"="forest"]({bbox});
      way["natural"="water"]({bbox});
    );
    out body geom;
    """
    try:
        async with httpx.AsyncClient(timeout=settings.http_timeout_seconds) as client:
            resp = await client.post(settings.overpass_api_url, data={"data": query})
            if resp.status_code != 200:
                return None
            data = resp.json()
    except Exception as exc:
        logger.warning("Overpass fallback failed: %s", exc)
        return None

    roads, buildings, forests, water = [], [], [], []
    for elem in data.get("elements", []):
        tags = elem.get("tags", {})
        geom = elem.get("geometry", [])
        if len(geom) < 2:
            continue
        pts = [
            list(latlon_to_local_xz(g["lat"], g["lon"], bounds.center_lat, bounds.center_lon))
            for g in geom
        ]
        eid = str(elem.get("id", ""))
        if "highway" in tags:
            roads.append(
                {
                    "id": f"ovp_r_{eid}",
                    "name": tags.get("name", ""),
                    "highway": tags["highway"],
                    "lanes": tags.get("lanes"),
                    "width_m": tags.get("width"),
                    "oneway": tags.get("oneway") in ("yes", "1", "true"),
                    "bridge": tags.get("bridge") == "yes",
                    "points": pts,
                }
            )
        elif "building" in tags and len(pts) >= 3:
            buildings.append(
                {
                    "id": f"ovp_b_{eid}",
                    "name": tags.get("name", ""),
                    "building": tags["building"],
                    "building_subtype": tags.get("building:use", ""),
                    "height": tags.get("height"),
                    "levels": tags.get("building:levels"),
                    "roof_shape": tags.get("roof:shape", ""),
                    "roof_color": tags.get("roof:colour", "") or tags.get("roof:color", ""),
                    "roof_material": tags.get("roof:material", ""),
                    "roof_height": tags.get("roof:height"),
                    "facade_color": tags.get("building:colour", "") or tags.get("building:color", ""),
                    "facade_material": tags.get("building:material", ""),
                    "polygon": pts,
                }
            )
        elif (tags.get("natural") == "wood" or tags.get("landuse") == "forest") and len(pts) >= 3:
            forests.append(
                {
                    "id": f"ovp_f_{eid}",
                    "source": "osm_wood",
                    "density": 0.78,
                    "polygon": pts,
                }
            )
        elif tags.get("natural") == "water" and len(pts) >= 3:
            water.append(
                {
                    "id": f"ovp_w_{eid}",
                    "name": tags.get("name", ""),
                    "water_type": "lake",
                    "polygon": pts,
                }
            )

    return {"roads": roads, "buildings": buildings, "forests": forests, "water": water}
