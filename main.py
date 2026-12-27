"""FastAPI backend for 1:1 Real-World Earth Map Streaming to Roblox Studio (Live Open-Data Stack).

Endpoints:
- GET /health
- GET /tile?lat=...&lon=...&zoom=15&lod=high
- GET /macro_layer?lat=...&lon=...&radius_km=50
- GET /cities?q=...&limit=20
- GET /locate?lat=...&lon=...
- GET /cache/stats
- POST /overrides/reload
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from cache import TileCache
from config import settings
from data_sources.geonames import geonames_index
from data_sources.map_tiles import fetch_2d_map_tile, fetch_2d_map_viewport
from data_sources.landcover_climate import (
    classify_koppen_climate,
    fetch_esa_worldcover,
    infer_esa_worldcover,
)
from data_sources.osm import fetch_osm_features
from data_sources.overture import fetch_overture_buildings
from data_sources.terrain import (
    fetch_terrarium_elevation_grid,
    infer_water_surface_and_depth,
)
from geo_utils import ensure_ccw, latlon_to_tile, tile_to_bounds
from models import (
    CityRecord,
    ForestFeature,
    LODLevel,
    LocateResponse,
    MacroLayerResponse,
    TileResponse,
    TileSourcesReport,
    WaterFeature,
)
from processing.buildings import load_custom_overrides, process_buildings
from processing.mock_baku import (
    build_mock_elevation_grid,
    generate_baku_fixture_features,
    generate_generic_offline_features,
    is_in_baku_fixture_region,
)
from processing.roads import process_roads

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("earthstream")

app = FastAPI(
    title=settings.app_name,
    version="2.0.0",
    description="Live open-source 1:1 Earth tile streaming & distant horizon HLOD backend for Roblox Studio.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

cache = TileCache(settings.cache_db_path, ttl_seconds=settings.cache_ttl_seconds)
_overrides_cache: dict[str, Any] = load_custom_overrides()


def _grid_size_for_lod(lod: LODLevel) -> int:
    if lod == "high":
        return settings.elevation_grid_high
    if lod == "medium":
        return settings.elevation_grid_medium
    return settings.elevation_grid_low


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "data_mode": settings.data_mode,
        "cache": cache.stats(),
        "overrides_loaded": {
            "height_overrides": len(_overrides_cache.get("height_overrides", [])),
            "inject_buildings": len(_overrides_cache.get("inject_buildings", [])),
        },
    }


@app.get("/cache/stats")
async def cache_stats() -> dict[str, Any]:
    return cache.stats()


@app.post("/overrides/reload")
async def reload_overrides() -> dict[str, Any]:
    """Reload custom_overrides.json and clear cached tiles so changes appear immediately."""
    global _overrides_cache
    _overrides_cache = load_custom_overrides()
    cleared = cache.invalidate_prefix("tile:")
    return {
        "status": "reloaded",
        "cleared_cached_tiles": cleared,
        "height_overrides": len(_overrides_cache.get("height_overrides", [])),
        "inject_buildings": len(_overrides_cache.get("inject_buildings", [])),
    }


@app.get("/locate", response_model=LocateResponse)
async def locate(
    lat: float = Query(40.36701, ge=-85.0, le=85.0),
    lon: float = Query(49.83539, ge=-180.0, le=180.0),
) -> LocateResponse:
    """Reverse-geocode nearest GeoNames city & known neighborhood for HUD location display."""
    return geonames_index.locate(lat, lon)


@app.get("/cities", response_model=list[CityRecord])
async def search_cities(
    q: str = Query("", description="City name or 2-letter country filter"),
    lat: float | None = Query(None),
    lon: float | None = Query(None),
    radius_km: float = Query(250.0, ge=5.0, le=20000.0),
    limit: int = Query(20, ge=1, le=100),
) -> list[CityRecord]:
    if lat is not None and lon is not None and not q:
        return geonames_index.nearby_cities(lat, lon, radius_km=radius_km)[:limit]
    return geonames_index.search(q, limit=limit)


@app.get("/map_tile/{z}/{x}/{y}")
async def get_map_tile(z: int, x: int, y: int) -> dict[str, Any]:
    """Cached single 2D slippy map tile (z=1..14) from live OpenFreeMap vector tiles."""
    return await fetch_2d_map_tile(z, x, y, cache)


@app.get("/map_view")
async def get_map_view(
    lat: float = Query(40.36701, ge=-85.0, le=85.0),
    lon: float = Query(49.83539, ge=-180.0, le=180.0),
    range_m: float = Query(6900.0, ge=150.0, le=12000000.0),
    aspect: float = Query(1.65, ge=0.5, le=3.0),
) -> dict[str, Any]:
    """Dedicated fast 2D full-Earth viewport endpoint (decoupled from 3D chunk streaming)."""
    t0 = time.perf_counter()
    res = await fetch_2d_map_viewport(lat, lon, range_m=range_m, aspect=aspect, cache=cache)
    logger.info(
        "[MAP_VIEW (%.3f, %.3f) range=%.0fm] z=%d tiles=%d | %.0fms",
        lat,
        lon,
        range_m,
        res["zoom"],
        res["tile_count"],
        (time.perf_counter() - t0) * 1000.0,
    )
    return res


@app.get("/macro_layer", response_model=MacroLayerResponse)
async def get_macro_layer(
    lat: float = Query(40.36701, ge=-85.0, le=85.0),
    lon: float = Query(49.83539, ge=-180.0, le=180.0),
    radius_km: float = Query(50.0, ge=5.0, le=250.0),
) -> MacroLayerResponse:
    """Lightweight distant horizon silhouettes (cities, mountain peaks, iconic high-rises)."""
    q_lat = round(lat, 2)
    q_lon = round(lon, 2)
    cache_key = f"macro:{q_lat}:{q_lon}:{int(round(radius_km))}"
    cached = cache.get(cache_key)
    if cached:
        return MacroLayerResponse(**cached)

    items = geonames_index.get_macro_items(lat, lon, radius_km=radius_km)
    resp = MacroLayerResponse(
        origin_lat=round(lat, 6),
        origin_lon=round(lon, 6),
        radius_km=radius_km,
        items=items,
    )
    cache.set(cache_key, resp.model_dump())
    return resp


@app.get("/tile", response_model=TileResponse)
async def get_tile(
    lat: float = Query(40.36701, ge=-85.0, le=85.0),
    lon: float = Query(49.83539, ge=-180.0, le=180.0),
    zoom: int = Query(settings.default_zoom, ge=settings.min_zoom, le=settings.max_zoom),
    lod: LODLevel = Query("high", description="LOD tier: high (OnFoot), medium (Car/Boat), low (Aircraft)"),
    mode: str | None = Query(None, description="Optional override: live | auto | always"),
    bypass_cache: bool = Query(False),
) -> TileResponse:
    """Stream one normalized, Roblox-ready real-world tile chunk from live open data."""
    t0 = time.perf_counter()
    active_mode = (mode or settings.data_mode).lower()
    tx, ty = latlon_to_tile(lat, lon, zoom)
    tile_id = f"{zoom}_{tx}_{ty}"
    cache_key = f"tile:v4:{tile_id}:{lod}:{active_mode}"

    if not bypass_cache:
        cached = cache.get(cache_key)
        if cached:
            loc = geonames_index.locate(lat, lon)
            logger.info(
                "[TILE %s | %s] CACHE_HIT (%.1fms) | sources=%s",
                tile_id,
                loc.label,
                (time.perf_counter() - t0) * 1000.0,
                cached.get("sources_used"),
            )
            return TileResponse(**cached)

    bounds = tile_to_bounds(tx, ty, zoom)
    grid_size = _grid_size_for_lod(lod)
    use_baku_fixture = is_in_baku_fixture_region(bounds.center_lat, bounds.center_lon)

    prefer_offline = active_mode == "always" or (
        active_mode == "auto" and use_baku_fixture
    )

    source_mode = "live_open_data"
    terrain_src = "Mapzen(LIVE)"
    osm_src = "OSM/OpenFreeMap(LIVE)"
    bldg_src = "Overture(LIVE)"
    wc_src = "WorldCover(LIVE)"

    grid = None
    landcover_grid: list[list[int]] = []
    raw_roads: list[dict[str, Any]] = []
    raw_buildings: list[dict[str, Any]] = []
    forests: list[ForestFeature] = []
    water: list[WaterFeature] = []
    climate = None
    landcover = "urban"

    if prefer_offline:
        grid = build_mock_elevation_grid(bounds, grid_size)
        fx = (
            generate_baku_fixture_features(bounds, grid, lod=lod)
            if use_baku_fixture
            else generate_generic_offline_features(bounds, grid)
        )
        source_mode = fx["source_mode"]
        climate = fx["climate"]
        landcover = fx["landcover"]
        raw_roads = fx["roads"]
        raw_buildings = fx["buildings"]
        forests = fx["forests"]
        water = fx["water"]
        terrain_src = f"MockTerrain({source_mode})"
        osm_src = f"MockOSM({source_mode})"
        bldg_src = f"MockBuildings({source_mode})"
        wc_src = f"MockWorldCover({landcover})"
    else:
        # Run all 4 live open-data adapters concurrently for low latency
        (
            (grid, terrain_src),
            (osm_data, osm_src),
            (overture_buildings, ovt_src),
            (wc_grid, wc_dominant, esa_forests, wc_src),
        ) = await asyncio.gather(
            fetch_terrarium_elevation_grid(bounds, grid_size=grid_size),
            fetch_osm_features(bounds),
            fetch_overture_buildings(bounds),
            fetch_esa_worldcover(bounds, grid_size=grid_size),
        )

        fallbacks = 0
        if grid is None:
            grid = build_mock_elevation_grid(bounds, grid_size)
            terrain_src = f"{terrain_src}->FALLBACK_MOCK"
            fallbacks += 1

        mid_elev = (grid.min_elev + grid.max_elev) * 0.5
        climate = classify_koppen_climate(bounds.center_lat, bounds.center_lon, mid_elev)

        if osm_data is None and overture_buildings is None:
            fx = (
                generate_baku_fixture_features(bounds, grid, lod=lod)
                if use_baku_fixture
                else generate_generic_offline_features(bounds, grid)
            )
            source_mode = f"{fx['source_mode']}_fallback"
            osm_src = f"{osm_src}->FALLBACK_MOCK"
            bldg_src = f"{ovt_src}->FALLBACK_MOCK"
            raw_roads = fx["roads"]
            raw_buildings = fx["buildings"]
            forests = fx["forests"]
            water = fx["water"]
            landcover = wc_dominant or fx["landcover"]
            landcover_grid = wc_grid
        else:
            raw_roads = (osm_data or {}).get("roads", [])
            osm_buildings = (osm_data or {}).get("buildings", [])

            if overture_buildings is not None and (len(overture_buildings) > 0 or len(osm_buildings) == 0):
                raw_buildings = overture_buildings
                bldg_src = ovt_src
            else:
                raw_buildings = osm_buildings
                bldg_src = f"{ovt_src}->OSM_FALLBACK({len(osm_buildings)})"
                fallbacks += 1

            # Combine OSM wood/park polygons + ESA WorldCover 2021 tree-cover patches
            for rf in (osm_data or {}).get("forests", []):
                poly = ensure_ccw(rf.get("polygon", []))
                if len(poly) >= 3:
                    forests.append(
                        ForestFeature(
                            id=str(rf.get("id", "forest")),
                            source="osm_wood",
                            density=float(rf.get("density", 0.72)),
                            biome=climate.biome,
                            polygon=poly,
                        )
                    )
            if len(forests) < 6 and esa_forests:
                for ef in esa_forests:
                    ef.biome = climate.biome
                    forests.append(ef)

            # Build real clipped water polygons with Mapzen Terrarium surface elevation & depth
            for rw in (osm_data or {}).get("water", []):
                poly = ensure_ccw(rw.get("polygon", []))
                if len(poly) >= 3:
                    wtype = str(rw.get("water_type", "lake"))
                    surf, min_d, avg_d, max_d = infer_water_surface_and_depth(
                        grid, poly, wtype, bounds.center_lat, bounds.center_lon
                    )
                    water.append(
                        WaterFeature(
                            id=str(rw.get("id", "water")),
                            name=str(rw.get("name", "")),
                            water_type=wtype,  # type: ignore[arg-type]
                            surface_elev=surf,
                            min_depth_m=min_d,
                            avg_depth_m=avg_d,
                            max_depth_m=max_d,
                            polygon=poly,
                        )
                    )

            landcover_grid = wc_grid
            landcover = wc_dominant or infer_esa_worldcover(
                len(raw_buildings), bool(water), bool(forests), climate
            )
            source_mode = "live_open_data" if fallbacks == 0 else "live_partial_fallback"

    roads = process_roads(raw_roads, grid, lod=lod)
    buildings = process_buildings(
        raw_buildings, bounds, grid, lod=lod, overrides=_overrides_cache
    )

    sources_report = TileSourcesReport(
        terrain=terrain_src,
        osm=osm_src,
        buildings=bldg_src,
        landcover=wc_src,
    )

    response = TileResponse(
        tile_id=tile_id,
        zoom=bounds.zoom,
        x=bounds.x,
        y=bounds.y,
        lod=lod,
        center_lat=round(bounds.center_lat, 6),
        center_lon=round(bounds.center_lon, 6),
        size_m=bounds.size_m,
        source_mode=source_mode,
        sources_used=sources_report,
        landcover=landcover,
        landcover_grid=landcover_grid,
        climate=climate,
        elevation_grid=grid,
        roads=roads,
        buildings=buildings,
        forests=forests,
        water=water,
    )
    cache.set(cache_key, response.model_dump())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    loc = geonames_index.locate(bounds.center_lat, bounds.center_lon)
    logger.info(
        "[TILE %s | %s | lod=%s] %s | %s | %s | %s | roads=%d bldgs=%d water=%d forests=%d | %.0fms",
        tile_id,
        loc.label,
        lod,
        terrain_src,
        osm_src,
        bldg_src,
        wc_src,
        len(roads),
        len(buildings),
        len(water),
        len(forests),
        elapsed_ms,
    )
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=settings.host, port=settings.port, reload=True)
