"""Building geometry normalization, Smart Height Fallback, regional architecture, and custom overrides."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

from config import settings
from geo_utils import (
    TileBounds,
    ensure_ccw,
    latlon_to_local_xz,
    local_xz_to_latlon,
    polygon_centroid,
    polygon_signed_area,
    sample_elevation_bilinear,
)
from models import ArchStyle, BuildingFeature, ElevationGrid, LODLevel

logger = logging.getLogger(__name__)

FLOOR_HEIGHT_M = 3.25


def classify_arch_style(
    lat: float, lon: float, building_type: str, height_m: float
) -> ArchStyle:
    """Assign regional architectural style (`arch_style`) based on geography and typology."""
    btype = (building_type or "yes").lower()

    # Tall glass/steel skyscrapers adopt modern_metro globally
    if height_m >= 52.0 or btype in ("skyscraper", "office_tower", "commercial_tower"):
        return "modern_metro"

    # Caucasus, Azerbaijan, Turkey, Middle East, Central Asia -> warm limestone/sandstone & balconies
    if 22.0 <= lat <= 44.5 and 32.0 <= lon <= 68.0:
        return "caucasus_middle_east"

    # Continental & Western Europe -> classic facades, mansards, tiled roofs
    if 36.0 <= lat <= 61.5 and -10.0 <= lon <= 32.0:
        return "europe"

    # Dense North American / East Asian / Australian metropolitan corridors
    if btype in ("commercial", "office", "retail", "hotel", "apartments") and height_m >= 26.0:
        return "modern_metro"

    return "default"


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    text = str(value).strip().lower().replace("m", "").replace(" ", "")
    try:
        v = float(text)
        return v if v > 0 else None
    except ValueError:
        return None


def estimate_smart_height(
    area_m2: float,
    district_density: float,
    building_type: str,
    seed_hash: int,
    is_dense_urban_core: bool = False,
) -> tuple[float, int]:
    """Estimate realistic building height when OSM/Overture lack `height` or `building:levels`.

    Distinguishes suburban/village/dacha districts (like Mardakan, where many small footprints
    sit closely together) from dense multi-story urban cores using `is_dense_urban_core`,
    footprint area (`area_m2`), typology (`building` tag), and deterministic micro-variation.
    """
    btype = (building_type or "yes").lower()

    if btype in ("shed", "garage", "garages", "kiosk", "hut", "greenhouse") or area_m2 < 60.0:
        return 3.2, 1
    if btype in ("house", "detached", "bungalow", "villa", "dacha", "cabin", "semidetached_house"):
        levels = 2 if (area_m2 >= 165.0 and seed_hash % 3 == 0) or area_m2 >= 240.0 else 1
        return round(levels * 3.2, 1), levels
    if btype in ("school", "kindergarten", "hospital", "clinic"):
        levels = 2 if area_m2 < 650.0 else 3
        return round(levels * 3.5, 1), levels
    if btype in ("church", "mosque", "cathedral", "civic", "public", "historic", "museum"):
        levels = max(2, min(5, int(round(2.0 + math.sqrt(max(area_m2, 50.0)) / 15.0))))
        return round(levels * 4.0, 1), levels
    if btype in ("industrial", "warehouse", "factory"):
        return round(6.8 + (seed_hash % 3) * 1.4, 1), 2
    if btype in ("commercial", "retail", "office", "hotel"):
        if not is_dense_urban_core:
            levels = 1 if area_m2 < 180.0 else (2 if area_m2 < 500.0 else 3)
            return round(levels * 3.5, 1), levels
        base_levels = 3.0 + min(10.0, district_density * 1.1) + min(8.0, area_m2 / 280.0)
        levels = max(2, min(22, int(round(base_levels))))
        return round(levels * 3.6, 1), levels
    if btype == "apartments":
        if not is_dense_urban_core:
            levels = 2 if area_m2 < 260.0 else (3 if area_m2 < 450.0 else 4)
            return round(levels * FLOOR_HEIGHT_M, 1), levels
        base_levels = 4.0 + min(8.0, district_density * 0.9) + min(6.0, area_m2 / 240.0)
        jitter = (seed_hash % 5) - 2
        levels = max(3, min(16, int(round(base_levels + jitter * 0.5))))
        return round(levels * FLOOR_HEIGHT_M, 1), levels

    # Generic `building=yes` or `residential`: strictly 1-2 floors in suburban/village areas!
    if not is_dense_urban_core:
        if area_m2 < 165.0:
            levels = 1
        elif area_m2 < 290.0:
            levels = 2 if (seed_hash % 3 == 0) else 1
        elif area_m2 < 540.0:
            levels = 2
        else:
            levels = 3 if (seed_hash % 2 == 0) else 2
        return round(levels * 3.2, 1), levels

    # Dense urban core fallback for untagged buildings
    if area_m2 < 95.0:
        levels = 2
    elif area_m2 < 220.0:
        levels = 3 + (seed_hash % 2)
    elif area_m2 < 500.0:
        levels = 4 + (seed_hash % 4)
    else:
        area_factor = min(7.0, math.log1p(max(area_m2, 20.0) / 140.0) * 2.5)
        levels = max(4, min(12, int(round(3.5 + area_factor + ((seed_hash % 3) - 1)))))

    return round(levels * FLOOR_HEIGHT_M, 1), levels


def load_custom_overrides(path: Path | None = None) -> dict[str, Any]:
    """Load `custom_overrides.json` containing building floor corrections and manual injections."""
    target = path or settings.custom_overrides_path
    if not target.exists():
        return {"height_overrides": [], "inject_buildings": []}
    try:
        with target.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return {
            "height_overrides": data.get("height_overrides", []),
            "inject_buildings": data.get("inject_buildings", []),
        }
    except Exception as exc:
        logger.warning("Could not load custom_overrides.json (%s): %s", target, exc)
        return {"height_overrides": [], "inject_buildings": []}


def process_buildings(
    raw_buildings: list[dict[str, Any]],
    bounds: TileBounds,
    grid: ElevationGrid,
    lod: LODLevel = "high",
    overrides: dict[str, Any] | None = None,
) -> list[BuildingFeature]:
    """Normalize footprints, apply smart height fallback + overrides, and enforce LOD limits."""
    ov = overrides if overrides is not None else load_custom_overrides()
    height_overrides = ov.get("height_overrides", [])
    inject_list = ov.get("inject_buildings", [])

    # Compute true urban morphology (distinguishes dense multi-story city cores from village/dacha districts!)
    tile_area_ha = max(1.0, (bounds.size_m * bounds.size_m) / 10000.0)
    district_density = len(raw_buildings) / tile_area_ha

    valid_areas: list[float] = []
    explicit_tagged = 0
    explicit_tall = 0
    for rb in raw_buildings:
        rp = rb.get("polygon") or []
        if len(rp) >= 3:
            a = abs(polygon_signed_area(rp))
            if a >= 14.0:
                valid_areas.append(a)
        eh = _parse_float(rb.get("height"))
        el = _parse_float(rb.get("levels"))
        bt = str(rb.get("building") or "yes").lower()
        if eh is not None or el is not None:
            explicit_tagged += 1
        if (eh is not None and eh >= 14.0) or (el is not None and el >= 4.0) or bt in ("apartments", "commercial", "office", "hotel", "skyscraper"):
            explicit_tall += 1

    valid_areas.sort()
    median_area = valid_areas[len(valid_areas) // 2] if valid_areas else 0.0
    tall_share = (explicit_tall / explicit_tagged) if explicit_tagged >= 5 else 0.0
    is_dense_urban_core = (median_area >= 205.0) or (explicit_tall >= 12 and tall_share >= 0.18)

    processed: list[BuildingFeature] = []
    half = bounds.size_m * 0.5

    def find_override(bid: str, lat: float, lon: float) -> dict[str, Any] | None:
        for rule in height_overrides:
            if rule.get("id") and rule["id"] == bid:
                return rule
            if "lat" in rule and "lon" in rule:
                radius_m = float(rule.get("radius_m", 20.0))
                rx, rz = latlon_to_local_xz(rule["lat"], rule["lon"], lat, lon)
                if math.hypot(rx, rz) <= radius_m:
                    return rule
        return None

    for idx, raw in enumerate(raw_buildings):
        poly = ensure_ccw(raw.get("polygon", []))
        if len(poly) < 3:
            continue

        area_m2 = abs(polygon_signed_area(poly))
        if area_m2 < (45.0 if lod == "low" else 14.0):
            continue

        cx, cz = polygon_centroid(poly)
        if abs(cx) > half + 25.0 or abs(cz) > half + 25.0:
            continue

        clat, clon = local_xz_to_latlon(cx, cz, bounds.center_lat, bounds.center_lon)
        bid = str(raw.get("id", f"b_{idx}"))
        btype = str(raw.get("building", "yes"))
        bsub = str(raw.get("building_subtype") or "")
        name = str(raw.get("name", ""))
        roof_shape = str(raw.get("roof_shape") or "").strip().lower()
        roof_color = str(raw.get("roof_color") or "").strip()
        roof_material = str(raw.get("roof_material") or "").strip().lower()
        roof_height_m = _parse_float(raw.get("roof_height"))
        facade_color = str(raw.get("facade_color") or "").strip()
        facade_material = str(raw.get("facade_material") or "").strip().lower()

        # Priority 1: Local custom_overrides.json match
        rule = find_override(bid, clat, clon)
        explicit_h = _parse_float(raw.get("height"))
        explicit_lv = _parse_float(raw.get("levels"))

        if rule is not None:
            if rule.get("height_m"):
                height_m = float(rule["height_m"])
                levels = int(rule.get("levels") or max(1, round(height_m / FLOOR_HEIGHT_M)))
            else:
                levels = int(rule.get("levels", 2))
                height_m = round(levels * FLOOR_HEIGHT_M, 1)
            height_source = "override"
            if rule.get("arch_style"):
                forced_style = rule["arch_style"]
            else:
                forced_style = None
            if rule.get("name"):
                name = str(rule["name"])
        elif explicit_h is not None:
            height_m = round(max(3.0, explicit_h), 1)
            levels = int(max(1, round(height_m / FLOOR_HEIGHT_M)))
            height_source = "explicit"
            forced_style = raw.get("arch_style")
        elif explicit_lv is not None:
            levels = max(1, int(round(explicit_lv)))
            height_m = round(levels * FLOOR_HEIGHT_M, 1)
            height_source = "levels"
            forced_style = raw.get("arch_style")
        else:
            seed_hash = abs(hash((bid, round(cx), round(cz)))) % 10000
            height_m, levels = estimate_smart_height(
                area_m2,
                district_density,
                btype,
                seed_hash,
                is_dense_urban_core=is_dense_urban_core,
            )
            height_source = "estimated"
            forced_style = raw.get("arch_style")

        arch_style: ArchStyle = (
            forced_style
            if forced_style in ("caucasus_middle_east", "europe", "modern_metro", "default")
            else classify_arch_style(clat, clon, btype, height_m)
        )

        # Anchor building base at lowest footprint corner so hills never leave floating corners
        corner_elevs = [
            sample_elevation_bilinear(
                grid.heights, p[0], p[1], grid.min_x, grid.max_x, grid.min_z, grid.max_z
            )
            for p in poly
        ]
        base_elev = round(min(corner_elevs) - 0.6, 2)

        processed.append(
            BuildingFeature(
                id=bid,
                name=name,
                building=btype,
                building_subtype=bsub,
                arch_style=arch_style,
                height_m=height_m,
                height_source=height_source,  # type: ignore[arg-type]
                levels=levels,
                base_elev=base_elev,
                center_lat=clat,
                center_lon=clon,
                roof_shape=roof_shape,
                roof_color=roof_color,
                roof_material=roof_material,
                roof_height_m=round(roof_height_m, 1) if roof_height_m else None,
                facade_color=facade_color,
                facade_material=facade_material,
                polygon=poly,
            )
        )

    # Inject manual buildings from custom_overrides.json (e.g., suburban dachas / missing homes)
    for inj in inject_list:
        ilat = float(inj["lat"])
        ilon = float(inj["lon"])
        if not (bounds.south <= ilat <= bounds.north and bounds.west <= ilon <= bounds.east):
            continue

        cx, cz = latlon_to_local_xz(ilat, ilon, bounds.center_lat, bounds.center_lon)
        w = float(inj.get("width_m", 12.0)) * 0.5
        d = float(inj.get("depth_m", 10.0)) * 0.5
        rot = math.radians(float(inj.get("rotation_deg", 0.0)))
        cr, sr = math.cos(rot), math.sin(rot)
        corners = [(-w, -d), (w, -d), (w, d), (-w, d)]
        poly = ensure_ccw(
            [[round(cx + x * cr - z * sr, 2), round(cz + x * sr + z * cr, 2)] for x, z in corners]
        )
        levels = int(inj.get("levels", 2))
        height_m = round(float(inj.get("height_m", levels * FLOOR_HEIGHT_M)), 1)
        btype = str(inj.get("building", "house"))
        style_raw = inj.get("arch_style")
        arch_style = (
            style_raw
            if style_raw in ("caucasus_middle_east", "europe", "modern_metro", "default")
            else classify_arch_style(ilat, ilon, btype, height_m)
        )
        base_elev = round(
            sample_elevation_bilinear(
                grid.heights, cx, cz, grid.min_x, grid.max_x, grid.min_z, grid.max_z
            )
            - 0.5,
            2,
        )
        processed.append(
            BuildingFeature(
                id=str(inj.get("id", f"override_inj_{len(processed)}")),
                name=str(inj.get("name", "Custom Building")),
                building=btype,
                arch_style=arch_style,
                height_m=height_m,
                height_source="override",
                levels=levels,
                base_elev=base_elev,
                center_lat=round(ilat, 6),
                center_lon=round(ilon, 6),
                polygon=poly,
            )
        )

    # Cap payload size for Roblox HttpService (prioritize taller/larger landmarks & overrides)
    cap = (
        settings.max_buildings_high
        if lod == "high"
        else settings.max_buildings_medium
        if lod == "medium"
        else settings.max_buildings_low
    )
    if len(processed) > cap:
        processed.sort(
            key=lambda b: (
                1 if b.height_source == "override" else 0,
                b.height_m * max(1.0, abs(polygon_signed_area(b.polygon))),
            ),
            reverse=True,
        )
        processed = processed[:cap]

    return processed
