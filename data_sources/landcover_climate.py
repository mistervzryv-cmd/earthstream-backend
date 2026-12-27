"""ESA WorldCover 2021 (10m live AWS S3 Cloud-Optimized GeoTIFFs) & Köppen-Geiger climate classification."""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Optional

import numpy as np

from config import settings
from geo_utils import TileBounds, ensure_ccw
from models import ClimateInfo, ForestFeature

logger = logging.getLogger(__name__)


# Official ESA WorldCover 2021 class IDs -> semantic names
ESA_WORLDCOVER_CLASSES = {
    10: "tree_cover",
    20: "shrubland",
    30: "grassland",
    40: "cropland",
    50: "urban",
    60: "bare_sparse",
    70: "snow_ice",
    80: "water",
    90: "wetland",
    95: "mangroves",
    100: "moss_lichen",
}


def _worldcover_cog_url(lat: float, lon: float) -> str:
    """Compute official ESA WorldCover 2021 3x3-degree COG URL on AWS S3."""
    lat_tile = int(math.floor(lat / 3.0) * 3)
    lon_tile = int(math.floor(lon / 3.0) * 3)
    ns = "N" if lat_tile >= 0 else "S"
    ew = "E" if lon_tile >= 0 else "W"
    return settings.esa_worldcover_s3_template.format(
        ns=ns, lat=abs(lat_tile), ew=ew, lon=abs(lon_tile)
    )


def _fetch_worldcover_sync(
    bounds: TileBounds, grid_size: int
) -> tuple[Optional[list[list[int]]], Optional[str], list[ForestFeature]]:
    """Read only the tile's bounding-box window via HTTP range from ESA WorldCover 2021 COG."""
    try:
        import rasterio  # type: ignore
        from rasterio.windows import from_bounds  # type: ignore
    except ImportError:
        logger.debug("rasterio not installed; skipping live ESA WorldCover COG read.")
        return None, None, []

    url = "/vsicurl/" + _worldcover_cog_url(bounds.center_lat, bounds.center_lon)
    try:
        with rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
            GDAL_HTTP_TIMEOUT=str(int(settings.http_timeout_seconds)),
            GDAL_HTTP_MAX_RETRY="1",
        ):
            with rasterio.open(url) as src:
                win = from_bounds(
                    bounds.west, bounds.south, bounds.east, bounds.north, src.transform
                )
                arr = src.read(1, window=win)
                if arr.size == 0:
                    return None, None, []
    except Exception as exc:
        logger.warning("ESA WorldCover COG fetch failed (%s): %s", url, exc)
        return None, None, []

    # Resample nearest-neighbor onto the exact NxN elevation grid (r=0 North -> r=N-1 South)
    h_px, w_px = arr.shape
    r_idx = np.linspace(0, h_px - 1, grid_size).astype(int)
    c_idx = np.linspace(0, w_px - 1, grid_size).astype(int)
    sampled = arr[np.ix_(r_idx, c_idx)]
    lc_grid: list[list[int]] = [[int(v) for v in row] for row in sampled.tolist()]

    # Dominant non-zero class
    vals, cnts = np.unique(arr[arr > 0], return_counts=True)
    dominant = "urban"
    if len(vals) > 0:
        dom_id = int(vals[int(np.argmax(cnts))])
        dominant = ESA_WORLDCOVER_CLASSES.get(dom_id, "grassland")

    # Extract coarse ESA WorldCover tree-cover (class 10) patches for BiomeForestBuilder
    esa_forests: list[ForestFeature] = []
    half = bounds.size_m * 0.5
    patch_n = 4
    cell_w = bounds.size_m / patch_n
    for pr in range(patch_n):
        r0 = int(pr * h_px / patch_n)
        r1 = max(r0 + 1, int((pr + 1) * h_px / patch_n))
        for pc in range(patch_n):
            c0 = int(pc * w_px / patch_n)
            c1 = max(c0 + 1, int((pc + 1) * w_px / patch_n))
            sub = arr[r0:r1, c0:c1]
            if sub.size == 0:
                continue
            tree_frac = float(np.mean((sub == 10) | (sub == 95)))
            if tree_frac >= 0.14:
                x0 = -half + pc * cell_w
                x1 = x0 + cell_w
                z0 = -half + pr * cell_w
                z1 = z0 + cell_w
                esa_forests.append(
                    ForestFeature(
                        id=f"esa_wc_{bounds.x}_{bounds.y}_{pr}_{pc}",
                        source="esa_worldcover",
                        density=round(min(0.95, max(0.35, tree_frac * 1.3)), 2),
                        biome="auto",
                        polygon=ensure_ccw([[x0, z0], [x1, z0], [x1, z1], [x0, z1]]),
                    )
                )

    return lc_grid, dominant, esa_forests


async def fetch_esa_worldcover(
    bounds: TileBounds, grid_size: int = 17
) -> tuple[list[list[int]], Optional[str], list[ForestFeature], str]:
    """Async wrapper for live ESA WorldCover 2021 10m COG sampling."""
    lc_grid, dominant, esa_forests = await asyncio.to_thread(
        _fetch_worldcover_sync, bounds, grid_size
    )
    if lc_grid is None:
        return [], None, [], "WorldCover(FALLBACK)"
    return lc_grid, dominant, esa_forests, f"WorldCover(LIVE:{dominant})"


def classify_koppen_climate(lat: float, lon: float, elevation_m: float = 0.0) -> ClimateInfo:
    """Classify Köppen-Geiger climate zone, biome, and snow/tree lines for any lat/lon/elevation."""
    abs_lat = abs(lat)

    if elevation_m >= 2600.0:
        return ClimateInfo(
            koppen="ET",
            name="Alpine Tundra",
            biome="alpine_tundra",
            snow_line_m=2800.0,
            tree_line_m=2100.0,
            ground_material="Rock",
            steep_material="Slate",
            arid_factor=0.25,
        )

    # Baku & Absheron Peninsula / Eastern Azerbaijan Caspian coast (Semi-arid steppe BSk)
    if 39.5 <= lat <= 41.0 and 48.8 <= lon <= 50.6:
        return ClimateInfo(
            koppen="BSk",
            name="Cold Semi-Arid (Caspian Steppe)",
            biome="caucasus_steppe_mixed",
            snow_line_m=2650.0,
            tree_line_m=2100.0,
            ground_material="Sandstone",
            steep_material="Rock",
            arid_factor=0.62,
        )

    # Greater Caucasus foothills / Azerbaijan / Georgia (Cfa/Dfb)
    if 38.4 <= lat <= 43.2 and 44.0 <= lon <= 49.0:
        if elevation_m >= 1200.0:
            return ClimateInfo(
                koppen="Dfb",
                name="Humid Continental (Caucasus Mountains)",
                biome="caucasus_conifer_alpine",
                snow_line_m=2700.0,
                tree_line_m=2150.0,
                ground_material="LeafyGrass",
                steep_material="Rock",
                arid_factor=0.15,
            )
        return ClimateInfo(
            koppen="Cfa",
            name="Humid Subtropical (Caucasus Forest)",
            biome="caucasus_broadleaf",
            snow_line_m=2800.0,
            tree_line_m=2200.0,
            ground_material="Grass",
            steep_material="Rock",
            arid_factor=0.2,
        )

    # East Asia humid subtropical (Tokyo, Seoul, Shanghai -> Cfa)
    if 24.0 <= lat <= 39.0 and 115.0 <= lon <= 146.0:
        return ClimateInfo(
            koppen="Cfa",
            name="Humid Subtropical (East Asia)",
            biome="temperate_broadleaf",
            snow_line_m=2700.0,
            tree_line_m=2200.0,
            ground_material="Grass",
            steep_material="Rock",
            arid_factor=0.12,
        )

    # Middle East / Sahara / Arabian desert belt
    if 15.0 <= abs_lat <= 33.5 and (-15.0 <= lon <= 65.0):
        return ClimateInfo(
            koppen="BWh",
            name="Hot Desert",
            biome="desert_shrub",
            snow_line_m=4800.0,
            tree_line_m=3200.0,
            ground_material="Sand",
            steep_material="Sandstone",
            arid_factor=0.92,
        )

    if abs_lat < 15.0:
        return ClimateInfo(
            koppen="Af",
            name="Tropical Rainforest",
            biome="tropical_rainforest",
            snow_line_m=4900.0,
            tree_line_m=3600.0,
            ground_material="LeafyGrass",
            steep_material="Basalt",
            arid_factor=0.05,
        )

    if 35.0 <= abs_lat <= 56.0:
        return ClimateInfo(
            koppen="Cfb",
            name="Oceanic Temperate",
            biome="temperate_broadleaf",
            snow_line_m=2400.0,
            tree_line_m=1850.0,
            ground_material="Grass",
            steep_material="Rock",
            arid_factor=0.15,
        )

    if 56.0 < abs_lat <= 68.0:
        return ClimateInfo(
            koppen="Dfc",
            name="Subarctic Taiga",
            biome="boreal_taiga",
            snow_line_m=1100.0,
            tree_line_m=950.0,
            ground_material="LeafyGrass",
            steep_material="Slate",
            arid_factor=0.1,
        )

    return ClimateInfo(
        koppen="EF",
        name="Polar Ice Cap",
        biome="polar_ice",
        snow_line_m=150.0,
        tree_line_m=0.0,
        ground_material="Snow",
        steep_material="Glacier",
        arid_factor=0.5,
    )


def infer_esa_worldcover(
    num_buildings: int,
    has_water: bool,
    has_forest: bool,
    climate: ClimateInfo,
) -> str:
    """Fallback ESA WorldCover 2021 inference if live COG is unavailable."""
    if num_buildings >= 12:
        return "urban"
    if has_water and num_buildings < 4:
        return "water"
    if has_forest:
        return "tree_cover"
    if climate.koppen in ("BWh", "BWk"):
        return "bare_sparse"
    if climate.koppen in ("BSk", "BSh"):
        return "shrubland"
    if climate.koppen in ("EF", "ET"):
        return "snow_ice"
    return "grassland"
