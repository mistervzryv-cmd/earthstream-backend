"""Configuration settings for the 1:1 Earth Map Streaming backend."""

from __future__ import annotations

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Application settings configurable via environment variables or .env."""

    app_name: str = "EarthStream 1:1 Roblox Backend"
    host: str = os.getenv("EARTHSTREAM_HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", os.getenv("EARTHSTREAM_PORT", "8000")))

    # Data source mode (default: "live" for real global open-source geospatial data):
    # - "live": queries OpenFreeMap/OSM, Overture Maps PMTiles, Mapzen Terrarium,
    #           and ESA WorldCover 2021 COGs with SQLite caching and graceful fallback on errors.
    # - "auto": uses Baku offline fixtures inside Baku bbox and live open data elsewhere.
    # - "always": strictly offline mock/procedural mode (useful for air-gapped tests).
    data_mode: str = os.getenv("EARTHSTREAM_DATA_MODE", "live")

    # SQLite cache database path and TTL
    cache_db_path: Path = Path(os.getenv("EARTHSTREAM_CACHE_DB_PATH", str(BASE_DIR / "tile_cache.sqlite3")))
    cache_ttl_seconds: int = 60 * 60 * 24 * 7  # 7 days

    # Local manual overrides JSON (missing dachas, corrected floor counts, etc.)
    custom_overrides_path: Path = BASE_DIR / "custom_overrides.json"

    # Optional local GeoNames cities15000.txt file (falls back to bundled global catalog)
    geonames_file_path: Path = BASE_DIR / "data" / "cities15000.txt"

    # Default slippy-map zoom level for streaming tiles (~930m at 40 deg lat, ~760m at 51 deg lat)
    default_zoom: int = 15
    min_zoom: int = 12
    max_zoom: int = 17

    # Elevation & ESA WorldCover grid resolution per tile
    elevation_grid_high: int = 17
    elevation_grid_medium: int = 13
    elevation_grid_low: int = 9

    # Open-source upstream endpoints (zero API keys required)
    openfreemap_tilejson_url: str = "https://tiles.openfreemap.org/planet"
    overpass_api_url: str = "https://overpass-api.de/api/interpreter"
    mapzen_terrarium_url: str = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
    overture_stac_url: str = "https://stac.overturemaps.org/catalog.json"
    overture_pmtiles_template: str = "https://tiles.overturemaps.org/{release}/buildings.pmtiles"
    overture_default_release: str = "2026-12-16.0"
    esa_worldcover_s3_template: str = (
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
        "ESA_WorldCover_10m_2021_v200_{ns}{lat:02d}{ew}{lon:03d}_Map.tif"
    )

    # HTTP timeout for upstream fetches (seconds)
    http_timeout_seconds: float = 8.0

    # Payload optimization limits for Roblox HttpService
    max_buildings_high: int = 240
    max_buildings_medium: int = 140
    max_buildings_low: int = 55
    max_roads_low_types: tuple[str, ...] = (
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "motorway_link",
        "trunk_link",
    )

    model_config = SettingsConfigDict(
        env_prefix="EARTHSTREAM_",
        env_file=".env",
        extra="ignore",
    )


settings = Settings()
