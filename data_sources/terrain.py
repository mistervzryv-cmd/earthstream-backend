"""Mapzen Terrain Tiles (Terrarium format on AWS) elevation & bathymetry decoder.

Terrarium RGB encoding formula (official Mapzen specification):
    elevation_m = (R * 256.0 + G + B / 256.0) - 32768.0
Includes SRTM radar-pit despiking so coastal/urban elevation voids (e.g. -350m single-pixel
glitches along Baku Bay) never distort terrain or water depth, while preserving real
hills, valleys, coastlines, and Caspian (-27m) / oceanic (0m) bathymetry.
"""

from __future__ import annotations

import io
import logging
import math
from typing import Optional

import httpx
import numpy as np
from PIL import Image

from config import settings
from geo_utils import TileBounds, sample_elevation_bilinear
from models import ElevationGrid

logger = logging.getLogger(__name__)


def _despike_and_smooth(elev_256: np.ndarray) -> np.ndarray:
    """Remove isolated SRTM radar void pits and smooth Terrarium quantization gently."""
    # Clamp extreme downward radar pits (> 30m below the 5th percentile of the tile)
    p05 = float(np.percentile(elev_256, 5))
    p99 = float(np.percentile(elev_256, 99.5))
    cleaned = np.clip(elev_256, p05 - 30.0, p99 + 15.0)

    # 3x3 Gaussian-like smoothing pass to remove 1-bit quantization steps
    padded = np.pad(cleaned, 1, mode="edge")
    smoothed = (
        padded[:-2, :-2]
        + padded[:-2, 1:-1] * 2.0
        + padded[:-2, 2:]
        + padded[1:-1, :-2] * 2.0
        + padded[1:-1, 1:-1] * 4.0
        + padded[1:-1, 2:] * 2.0
        + padded[2:, :-2]
        + padded[2:, 1:-1] * 2.0
        + padded[2:, 2:]
    ) / 16.0
    return smoothed


async def fetch_terrarium_elevation_grid(
    bounds: TileBounds, grid_size: int = 17
) -> tuple[Optional[ElevationGrid], str]:
    """Fetch Mapzen Terrarium PNG tile from AWS S3 and resample to a smooth NxN ElevationGrid."""
    url = settings.mapzen_terrarium_url.format(z=bounds.zoom, x=bounds.x, y=bounds.y)
    try:
        async with httpx.AsyncClient(timeout=settings.http_timeout_seconds) as client:
            resp = await client.get(url)
            if resp.status_code != 200:
                logger.warning("Mapzen Terrarium HTTP %s for %s", resp.status_code, url)
                return None, f"Mapzen(HTTP_{resp.status_code})"
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception as exc:
        logger.warning("Mapzen Terrarium fetch failed (%s): %s", url, exc)
        return None, "Mapzen(TIMEOUT)"

    arr = np.asarray(img, dtype=np.float32)
    elev_256 = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
    smoothed = _despike_and_smooth(elev_256)

    # Sample evenly across [0..255] so adjacent tile edges share identical border elevations
    indices = np.linspace(0, smoothed.shape[0] - 1, grid_size)
    heights: list[list[float]] = []
    min_e = float("inf")
    max_e = float("-inf")

    for r_f in indices:
        r0 = int(math.floor(r_f))
        r1 = min(smoothed.shape[0] - 1, r0 + 1)
        dr = r_f - r0
        row_vals: list[float] = []
        for c_f in indices:
            c0 = int(math.floor(c_f))
            c1 = min(smoothed.shape[1] - 1, c0 + 1)
            dc = c_f - c0
            h = (
                smoothed[r0, c0] * (1.0 - dc) * (1.0 - dr)
                + smoothed[r0, c1] * dc * (1.0 - dr)
                + smoothed[r1, c0] * (1.0 - dc) * dr
                + smoothed[r1, c1] * dc * dr
            )
            val = round(float(h), 2)
            row_vals.append(val)
            if val < min_e:
                min_e = val
            if val > max_e:
                max_e = val
        heights.append(row_vals)

    half = round(bounds.size_m * 0.5, 2)
    grid = ElevationGrid(
        rows=grid_size,
        cols=grid_size,
        min_x=-half,
        max_x=half,
        min_z=-half,
        max_z=half,
        min_elev=round(min_e, 2),
        max_elev=round(max_e, 2),
        heights=heights,
    )
    return grid, "Mapzen(LIVE)"


def infer_water_surface_and_depth(
    grid: ElevationGrid,
    polygon: list[list[float]],
    water_type: str,
    center_lat: float,
    center_lon: float,
) -> tuple[float, float, float, float]:
    """Infer accurate water surface elevation + (min_depth, avg_depth, max_depth) from Mapzen Terrarium.

    Handles below-sea-level basins (Caspian Sea ~ -27.0m), tidal oceans/estuaries (~ 0.0m),
    and elevated inland rivers/lakes (e.g. River Thames, mountain lakes).
    """
    is_caspian = 36.5 <= center_lat <= 47.2 and 46.5 <= center_lon <= 54.5

    # Sample elevations at polygon vertices & centroid
    samples: list[float] = []
    if polygon:
        cx = sum(p[0] for p in polygon) / len(polygon)
        cz = sum(p[1] for p in polygon) / len(polygon)
        samples.append(
            sample_elevation_bilinear(
                grid.heights, cx, cz, grid.min_x, grid.max_x, grid.min_z, grid.max_z
            )
        )
        for p in polygon:
            samples.append(
                sample_elevation_bilinear(
                    grid.heights, p[0], p[1], grid.min_x, grid.max_x, grid.min_z, grid.max_z
                )
            )

    if is_caspian and water_type in ("sea", "harbor", "lake") and (not samples or min(samples) < -18.0):
        surface_elev = -27.0
    elif water_type == "sea":
        surface_elev = 0.0
    elif samples:
        # Inland river/lake: slightly above lowest bed elevation along the polygon
        samples_sorted = sorted(samples)
        surface_elev = round(samples_sorted[len(samples_sorted) // 3] + 0.6, 2)
    else:
        surface_elev = 0.0

    depths = [surface_elev - h for row in grid.heights for h in row if h < surface_elev]
    if not depths:
        return surface_elev, 1.5, 4.5, 9.0
    return (
        surface_elev,
        round(max(0.6, min(depths)), 2),
        round(sum(depths) / len(depths), 2),
        round(max(depths), 2),
    )
