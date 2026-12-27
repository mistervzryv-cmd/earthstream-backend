"""Overture Maps Foundation (`buildings` theme) live PMTiles adapter.

Reads directly from Overture's public PMTiles CDN (`https://tiles.overturemaps.org/{release}/buildings.pmtiles`)
using HTTP Range requests via `pmtiles` + `mapbox-vector-tile`:
- Zero API keys required.
- Auto-discovers the latest Overture release from `https://stac.overturemaps.org/catalog.json`.
- Caches decoded z14 Overture parent tiles in memory so all four z15 sub-tiles slice out instantaneously.
- Extracts footprints, `height`, `num_floors`, `class`, and `names` cleanly into local meter coordinates.
"""

from __future__ import annotations

import asyncio
import gzip
import logging
import threading
from collections import OrderedDict
from typing import Any

import httpx

from config import settings
from geo_utils import TileBounds

logger = logging.getLogger(__name__)

_pmtiles_lock = threading.Lock()
_resolved_pmtiles_url: str | None = None
_overture_parent_cache: OrderedDict[tuple[int, int, int], dict[str, Any]] = OrderedDict()
_OVERTURE_CACHE_MAX = 24
_pmtiles_reader: Any = None
_pmtiles_http_client: httpx.Client | None = None


def _resolve_latest_overture_pmtiles_url() -> str:
    """Resolve the newest Overture Maps release from official STAC catalog, with safe default."""
    global _resolved_pmtiles_url
    if _resolved_pmtiles_url:
        return _resolved_pmtiles_url

    release = settings.overture_default_release
    try:
        with httpx.Client(timeout=5.0, follow_redirects=True) as client:
            resp = client.get(settings.overture_stac_url)
            if resp.status_code == 200:
                links = resp.json().get("links", [])
                children = [l["href"] for l in links if l.get("rel") == "child" and "catalog.json" in l.get("href", "")]
                if children:
                    # e.g. https://stac.overturemaps.org/2026-12-16.0/catalog.json -> 2026-12-16.0
                    parts = children[-1].rstrip("/").split("/")
                    if len(parts) >= 2:
                        candidate = parts[-2]
                        url = settings.overture_pmtiles_template.format(release=candidate)
                        probe = client.get(url, headers={"Range": "bytes=0-15"})
                        if probe.status_code in (200, 206) and probe.content.startswith(b"PMTiles"):
                            release = candidate
    except Exception as exc:
        logger.debug("Overture STAC discovery fallback to default %s: %s", release, exc)

    _resolved_pmtiles_url = settings.overture_pmtiles_template.format(release=release)
    logger.info("Using live Overture Maps buildings PMTiles: %s", _resolved_pmtiles_url)
    return _resolved_pmtiles_url


def _fetch_overture_parent_sync(z: int, tx: int, ty: int) -> dict[str, Any] | None:
    """Synchronous HTTP-Range PMTiles read (run in worker thread via asyncio.to_thread)."""
    global _pmtiles_reader, _pmtiles_http_client
    try:
        import mapbox_vector_tile  # type: ignore
        from pmtiles.reader import Reader  # type: ignore
    except ImportError:
        logger.warning("pmtiles or mapbox-vector-tile not installed; Overture adapter disabled.")
        return None

    parent_key = (z, tx, ty)
    with _pmtiles_lock:
        cached = _overture_parent_cache.get(parent_key)
        if cached is not None:
            _overture_parent_cache.move_to_end(parent_key)
            return cached

        if _pmtiles_reader is None:
            url = _resolve_latest_overture_pmtiles_url()
            _pmtiles_http_client = httpx.Client(
                timeout=settings.http_timeout_seconds, follow_redirects=True
            )

            def get_bytes(offset: int, length: int) -> bytes:
                assert _pmtiles_http_client is not None
                r = _pmtiles_http_client.get(
                    url, headers={"Range": f"bytes={offset}-{offset + length - 1}"}
                )
                r.raise_for_status()
                return r.content

            _pmtiles_reader = Reader(get_bytes)

        try:
            tile_bytes = _pmtiles_reader.get(z, tx, ty)
        except Exception as exc:
            logger.warning("Overture PMTiles read failed for (%d/%d/%d): %s", z, tx, ty, exc)
            return None

        if not tile_bytes:
            # Empty tile (e.g., open Caspian Sea / ocean) -> valid empty live result
            empty: dict[str, Any] = {"building": {"extent": 4096, "features": []}}
            _overture_parent_cache[parent_key] = empty
            return empty

        if tile_bytes[:2] == b"\x1f\x8b":
            tile_bytes = gzip.decompress(tile_bytes)
        decoded = mapbox_vector_tile.decode(tile_bytes)
        _overture_parent_cache[parent_key] = decoded
        if len(_overture_parent_cache) > _OVERTURE_CACHE_MAX:
            _overture_parent_cache.popitem(last=False)
        return decoded


async def fetch_overture_buildings(
    bounds: TileBounds,
) -> tuple[list[dict[str, Any]] | None, str]:
    """Fetch live Overture Maps `buildings` footprints & heights for `bounds`.

    Returns (list_of_raw_buildings_or_None, source_label).
    """
    # Overture PMTiles buildings max_zoom is 14
    z = min(bounds.zoom, 14)
    scale_shift = bounds.zoom - z
    tx = bounds.x >> scale_shift
    ty = bounds.y >> scale_shift

    decoded = await asyncio.to_thread(_fetch_overture_parent_sync, z, tx, ty)
    if decoded is None:
        return None, "Overture(UNAVAILABLE)"

    bldg_layer = decoded.get("building") or {}
    features = bldg_layer.get("features") or []
    extent = float(bldg_layer.get("extent", 4096))

    sub_count = 1 << scale_shift
    sub_x = bounds.x - (tx << scale_shift)
    sub_y = bounds.y - (ty << scale_shift)
    half = bounds.size_m * 0.5

    def mvt_to_local(px: float, py: float) -> list[float]:
        u_parent = px / extent
        v_parent = 1.0 - (py / extent)
        u_local = u_parent * sub_count - sub_x
        v_local = v_parent * sub_count - sub_y
        return [
            round((u_local - 0.5) * bounds.size_m, 2),
            round((v_local - 0.5) * bounds.size_m, 2),
        ]

    results: list[dict[str, Any]] = []
    for idx, feat in enumerate(features):
        props = feat.get("properties") or {}
        if props.get("is_underground") is True:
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
        for p_i, rings in enumerate(polys):
            if not rings:
                continue
            pts = [mvt_to_local(p[0], p[1]) for p in rings[0]]
            if len(pts) < 3:
                continue
            # Keep buildings whose centroid lies inside this z15 tile
            cx = sum(p[0] for p in pts) / len(pts)
            cz = sum(p[1] for p in pts) / len(pts)
            if abs(cx) > half + 8.0 or abs(cz) > half + 8.0:
                continue

            results.append(
                {
                    "id": f"ovt_{props.get('id', f'{idx}_{p_i}')}",
                    "name": str(props.get("@name") or props.get("name") or props.get("primary_name") or ""),
                    "building": str(props.get("class") or props.get("subtype") or "yes"),
                    "building_subtype": str(props.get("subtype") or ""),
                    "height": props.get("height"),
                    "levels": props.get("num_floors"),
                    "roof_shape": str(props.get("roof_shape") or ""),
                    "roof_color": str(props.get("roof_color") or ""),
                    "roof_material": str(props.get("roof_material") or ""),
                    "roof_height": props.get("roof_height"),
                    "facade_color": str(props.get("facade_color") or ""),
                    "facade_material": str(props.get("facade_material") or ""),
                    "polygon": pts,
                }
            )

    return results, f"Overture(LIVE:{len(results)})"
