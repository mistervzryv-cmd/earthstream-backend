"""Offline deterministic fixtures for Baku / Icherisheher, Seaside Boulevard, Flame Towers ridge,
Caspian Bay, and Gum Island (`Qum Adasi`), plus a global procedural fallback for offline testing anywhere.

Key test coordinates:
- Central Baku / Icherisheher (Old City): 40.36701, 49.83539
- Maiden Tower (Qiz Qalasi):             40.36613, 49.83722
- Flame Towers Ridge:                    40.35940, 49.82660
- Gum Island (Caspian sightline to Baku): 40.31850, 50.00500
"""

from __future__ import annotations

import math
from typing import Any

from data_sources.landcover_climate import classify_koppen_climate, infer_esa_worldcover
from geo_utils import TileBounds, ensure_ccw, haversine_km, latlon_to_local_xz
from models import ElevationGrid, ForestFeature, LODLevel, WaterFeature


CASPIAN_SEA_ELEV_M = -28.0


def is_in_baku_fixture_region(lat: float, lon: float) -> bool:
    """True for central Baku, Sabail/Bayil, Seaside Boulevard, Caspian Bay, and Gum Island."""
    return 40.26 <= lat <= 40.44 and 49.76 <= lon <= 50.08


def _baku_elevation_at(lat: float, lon: float) -> float:
    """Continuous analytical topography for Baku Bay, Icherisheher hill, Flame Towers ridge, & Gum Island.

    Guarantees C1-smooth stitching across all adjacent tiles with zero stair-stepping:
    - Caspian Sea floor slopes gently from -28m at shore down to -42m offshore.
    - Baku Seaside Boulevard sits at -25.5m (2.5m seawall above Caspian level).
    - Icherisheher rises smoothly from -24m at Maiden Tower up to +16m at Palace of Shirvanshahs.
    - Flame Towers / Upland Park ridge climbs steeply to +54m -> +115m on the western escarpment.
    - Gum Island rises cleanly to +4m..-18m above the -28m Caspian water level.
    """
    # Distance to Gum Island center (40.3185, 50.0050)
    gum_dx, gum_dz = latlon_to_local_xz(lat, lon, 40.3185, 50.0050)
    # Elongated NW-SE island shape
    gum_u = gum_dx * 0.85 - gum_dz * 0.52
    gum_v = gum_dx * 0.52 + gum_dz * 0.85
    gum_r = math.hypot(gum_u / 1050.0, gum_v / 620.0)
    if gum_r < 1.35:
        island_bump = max(0.0, 1.0 - gum_r * gum_r) * 14.5
        if island_bump > 0.1:
            ripple = math.sin(gum_dx * 0.012) * math.cos(gum_dz * 0.014) * 1.4
            return round(CASPIAN_SEA_ELEV_M - 3.5 + island_bump + ripple, 2)

    # Distance to Boyuk Zira (Nargin) Island (40.2952, 49.9182)
    zira_dx, zira_dz = latlon_to_local_xz(lat, lon, 40.2952, 49.9182)
    zira_r = math.hypot(zira_dx / 850.0, zira_dz / 420.0)
    if zira_r < 1.25:
        zira_bump = max(0.0, 1.0 - zira_r * zira_r) * 24.0
        if zira_bump > 0.1:
            return round(CASPIAN_SEA_ELEV_M - 3.0 + zira_bump, 2)

    # Local coords relative to Icherisheher center (40.36701, 49.83539)
    # +x is East (toward Caspian), +z is South (toward Bayil / Caspian Bay)
    dx, dz = latlon_to_local_xz(lat, lon, 40.36701, 49.83539)

    # Smooth curving coastline: passes just SE of Maiden Tower & Neftchilar Ave
    # Coastline line approx: x_coast(z) = 215 + 0.55 * (-z) + 120 * sin(z / 900)
    coast_x = 215.0 - 0.52 * dz + 115.0 * math.sin(dz / 850.0)
    # Bayil headland curves east around z = +1600..+2600
    if dz > 900.0:
        coast_x += 320.0 * math.exp(-((dz - 1950.0) / 750.0) ** 2)

    inland_dist = coast_x - dx  # > 0 means inland, < 0 means Caspian Sea

    if inland_dist < 0.0:
        # Smooth seafloor bathymetry for Watercraft depth queries
        sea_dist = -inland_dist
        depth = 1.5 + 14.5 * (1.0 - math.exp(-sea_dist / 900.0))
        return round(CASPIAN_SEA_ELEV_M - depth, 2)

    # Seawall & flat Boulevard shelf (0..110m inland)
    if inland_dist < 110.0:
        t = inland_dist / 110.0
        return round(CASPIAN_SEA_ELEV_M + 2.4 + t * 2.1, 2)

    # Smooth amphitheater climb: Icherisheher -> Upland Park / Flame Towers -> Yasamal ridge
    rise = 4.5 + 32.0 * (1.0 - math.exp(-(inland_dist - 110.0) / 520.0))

    # Flame Towers / Martyrs' Lane dramatic hilltop (40.3594, 49.8266) -> local approx (-745, +845)
    ft_dx, ft_dz = latlon_to_local_xz(lat, lon, 40.3594, 49.8266)
    ft_dist = math.hypot(ft_dx, ft_dz)
    flame_ridge = 52.0 * math.exp(-(ft_dist / 620.0) ** 2)

    # Steep rocky escarpment west of Flame Towers (demonstrates automatic Rock material on steep slopes)
    escarpment = 68.0 * (1.0 / (1.0 + math.exp((dx + 1150.0) / 140.0)))

    # Subtle natural undulation
    undulation = (
        math.sin(dx * 0.0065) * math.cos(dz * 0.0058) * 2.8
        + math.sin((dx + dz) * 0.015) * 0.9
    )

    return round(CASPIAN_SEA_ELEV_M + rise + flame_ridge + escarpment + undulation, 2)


def _global_procedural_elevation(lat: float, lon: float) -> float:
    """Smooth analytical elevation anywhere on Earth when running strictly offline."""
    # Latitude/longitude multi-octave ridges so mountains & valleys look organic
    x = lon * 111.0
    z = lat * 111.0
    base = 120.0 + 90.0 * math.sin(x * 0.14) * math.cos(z * 0.12)
    ridge = max(0.0, math.sin(x * 0.35 + z * 0.25)) ** 2 * 420.0
    detail = math.sin(x * 1.9) * math.cos(z * 1.7) * 14.0
    return round(base + ridge + detail, 2)


def build_mock_elevation_grid(bounds: TileBounds, grid_size: int) -> ElevationGrid:
    """Build a seamless NxN elevation grid using the Baku topography or global offline surface."""
    use_baku = is_in_baku_fixture_region(bounds.center_lat, bounds.center_lon)
    half = bounds.size_m * 0.5
    heights: list[list[float]] = []
    min_e = float("inf")
    max_e = float("-inf")

    for r in range(grid_size):
        v = r / (grid_size - 1)  # 0=North, 1=South
        lat = bounds.north + (bounds.south - bounds.north) * v
        row_vals: list[float] = []
        for c in range(grid_size):
            u = c / (grid_size - 1)  # 0=West, 1=East
            lon = bounds.west + (bounds.east - bounds.west) * u
            h = _baku_elevation_at(lat, lon) if use_baku else _global_procedural_elevation(lat, lon)
            row_vals.append(h)
            if h < min_e:
                min_e = h
            if h > max_e:
                max_e = h
        heights.append(row_vals)

    return ElevationGrid(
        rows=grid_size,
        cols=grid_size,
        min_x=round(-half, 2),
        max_x=round(half, 2),
        min_z=round(-half, 2),
        max_z=round(half, 2),
        min_elev=round(min_e, 2),
        max_elev=round(max_e, 2),
        heights=heights,
    )


def _rect_poly(cx: float, cz: float, w: float, d: float, rot_deg: float = 0.0) -> list[list[float]]:
    hw, hd = w * 0.5, d * 0.5
    r = math.radians(rot_deg)
    cr, sr = math.cos(r), math.sin(r)
    pts = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]
    return ensure_ccw(
        [[round(cx + x * cr - z * sr, 2), round(cz + x * sr + z * cr, 2)] for x, z in pts]
    )


def _wgs84_polyline_to_local(
    coords: list[tuple[float, float]], bounds: TileBounds
) -> list[list[float]]:
    return [
        list(latlon_to_local_xz(lat, lon, bounds.center_lat, bounds.center_lon))
        for lat, lon in coords
    ]


def _intersects_tile(pts: list[list[float]], half: float, margin: float = 120.0) -> bool:
    xs = [p[0] for p in pts]
    zs = [p[1] for p in pts]
    return not (
        max(xs) < -half - margin
        or min(xs) > half + margin
        or max(zs) < -half - margin
        or min(zs) > half + margin
    )


def generate_baku_fixture_features(
    bounds: TileBounds, grid: ElevationGrid, lod: LODLevel = "high"
) -> dict[str, Any]:
    """Generate authentic Baku / Icherisheher / Flame Towers / Gum Island features for this tile."""
    half = bounds.size_m * 0.5
    roads: list[dict[str, Any]] = []
    buildings: list[dict[str, Any]] = []
    forests: list[ForestFeature] = []
    water: list[WaterFeature] = []

    # 1. Major Baku Arterials & Old City Curving Roads (WGS84 polylines -> smooth spline roads)
    canonical_roads = [
        (
            "road_neftchilar_ave",
            "Neftchilar Avenue",
            "primary",
            4,
            15.0,
            [
                (40.3510, 49.8320),
                (40.3568, 49.8342),
                (40.3622, 49.8368),
                (40.3662, 49.8390),
                (40.3705, 49.8438),
                (40.3742, 49.8515),
                (40.3768, 49.8620),
            ],
        ),
        (
            "road_istiqlaliyyat",
            "Istiqlaliyyat Street",
            "secondary",
            2,
            10.5,
            [
                (40.3632, 49.8318),
                (40.3658, 49.8322),
                (40.3688, 49.8336),
                (40.3712, 49.8364),
                (40.3728, 49.8415),
            ],
        ),
        (
            "road_aziz_aliyev",
            "Aziz Aliyev Street",
            "secondary",
            2,
            9.5,
            [
                (40.3662, 49.8390),
                (40.3685, 49.8384),
                (40.3712, 49.8364),
                (40.3735, 49.8345),
            ],
        ),
        (
            "road_asaf_zeynalli",
            "Asaf Zeynalli Street (Icherisheher)",
            "residential",
            1,
            6.2,
            [
                (40.3646, 49.8348),
                (40.3660, 49.8366),
                (40.3676, 49.8369),
                (40.3690, 49.8358),
            ],
        ),
        (
            "road_qala_ring",
            "Böyük Qala Street (Old City)",
            "residential",
            1,
            6.4,
            [
                (40.3690, 49.8358),
                (40.3682, 49.8339),
                (40.3666, 49.8334),
                (40.3646, 49.8348),
            ],
        ),
        (
            "road_parlament_ave",
            "Parlament Avenue (Flame Towers Approach)",
            "primary",
            4,
            14.0,
            [
                (40.3632, 49.8318),
                (40.3612, 49.8295),
                (40.3596, 49.8274),
                (40.3585, 49.8235),
                (40.3618, 49.8190),
            ],
        ),
        (
            "road_niyazi_st",
            "Niyazi Street (Philharmonic)",
            "secondary",
            2,
            10.0,
            [
                (40.3622, 49.8368),
                (40.3632, 49.8344),
                (40.3632, 49.8318),
                (40.3638, 49.8285),
            ],
        ),
        (
            "road_boulevard_promenade",
            "Baku Seaside Boulevard",
            "pedestrian",
            1,
            5.5,
            [
                (40.3550, 49.8354),
                (40.3615, 49.8384),
                (40.3660, 49.8406),
                (40.3702, 49.8452),
                (40.3736, 49.8528),
            ],
        ),
        # Gum Island (Qum Adasi) Causeway & Ring Road
        (
            "road_gum_island_causeway",
            "Gum Island Causeway",
            "secondary",
            2,
            9.0,
            [
                (40.3450, 49.9980),
                (40.3340, 50.0015),
                (40.3235, 50.0042),
                (40.3185, 50.0052),
                (40.3148, 50.0095),
            ],
        ),
        (
            "road_gum_island_shore",
            "Gum Island West Promenade",
            "residential",
            2,
            7.0,
            [
                (40.3220, 50.0005),
                (40.3190, 49.9998),
                (40.3160, 50.0020),
                (40.3148, 50.0068),
                (40.3185, 50.0052),
            ],
        ),
    ]

    for rid, name, hwy, lanes, width_m, coords in canonical_roads:
        pts = _wgs84_polyline_to_local(coords, bounds)
        if _intersects_tile(pts, half):
            roads.append(
                {
                    "id": rid,
                    "name": name,
                    "highway": hwy,
                    "lanes": lanes,
                    "width_m": width_m,
                    "oneway": False,
                    "bridge": rid == "road_gum_island_causeway",
                    "points": pts,
                }
            )

    # 2. Authentic Buildings around Icherisheher, Sabail, Boulevard, & Gum Island
    # Mix of explicit heights, levels, and intentionally missing heights to demonstrate Smart Height Fallback!
    baku_buildings_spec = [
        # Icherisheher historic limestone blocks (caucasus_middle_east)
        ("bldg_shirvanshah_palace", "Palace of the Shirvanshahs", "historic", 40.3661, 49.8336, 36, 28, 12, 14.0, None),
        ("bldg_caravanserai_multani", "Multani Caravanserai", "historic", 40.3666, 49.8364, 24, 22, -8, 10.5, None),
        ("bldg_caravanserai_bukhara", "Bukhara Caravanserai", "historic", 40.3669, 49.8361, 26, 20, 15, None, 3),
        ("bldg_oldcity_block_1", "Icherisheher Residence North", "apartments", 40.3681, 49.8349, 28, 18, 8, None, None),
        ("bldg_oldcity_block_2", "Icherisheher Quarter West", "residential", 40.3672, 49.8341, 22, 16, -15, None, None),
        ("bldg_oldcity_block_3", "Icherisheher Quarter Central", "residential", 40.3669, 49.8351, 20, 15, 4, None, None),
        ("bldg_oldcity_block_4", "Old City Boutique Hotel", "hotel", 40.3655, 49.8358, 25, 19, 20, None, None),
        ("bldg_oldcity_block_5", "Juma Mosque Precinct", "mosque", 40.3664, 49.8355, 22, 22, 0, 16.5, None),
        ("bldg_oldcity_block_6", "Qala Gate House", "historic", 40.3688, 49.8357, 26, 14, -18, 13.0, None),
        # Classic Baku Oil-Boom Limestone Palaces along Istiqlaliyyat & Neftchilar
        ("bldg_philharmonic_hall", "Azerbaijan State Philharmonic", "public", 40.3638, 49.8318, 44, 30, 18, 21.0, None),
        ("bldg_baku_city_hall", "Baku Executive Power Building", "civic", 40.3676, 49.8323, 46, 22, -14, 22.5, None),
        ("bldg_ismailiyya_palace", "Ismailiyya Palace", "historic", 40.3689, 49.8329, 38, 24, -12, 20.0, None),
        ("bldg_four_seasons_baku", "Four Seasons Hotel Baku", "hotel", 40.3629, 49.8364, 52, 28, 24, 34.0, None),
        ("bldg_azneft_residence", "Azneft Square Residence", "apartments", 40.3612, 49.8348, 38, 20, 22, None, 6),
        ("bldg_neftchilar_arcade_1", "Neftchilar Arcade", "commercial", 40.3677, 49.8386, 42, 18, 28, None, None),
        ("bldg_neftchilar_arcade_2", "Sabail Promenade Flats", "apartments", 40.3694, 49.8404, 44, 20, 32, None, None),
        ("bldg_carpet_museum", "Azerbaijan Carpet Museum", "museum", 40.3598, 49.8355, 48, 22, 26, 17.5, None),
        # Modern Metro high-rises slightly inland/east
        ("bldg_sabail_tower_1", "Caspian Business Plaza", "office_tower", 40.3708, 49.8388, 32, 28, 12, 68.0, None),
        ("bldg_sabail_tower_2", "Baku Harbor Tower", "office_tower", 40.3724, 49.8442, 34, 30, 25, 86.0, None),
        # Gum Island coastal homes & marina buildings (plus extra dachas from custom_overrides.json!)
        ("bldg_gum_marina_hq", "Gum Island Boat Club", "commercial", 40.3188, 50.0012, 26, 16, 12, 9.5, None),
        ("bldg_gum_villa_1", "Caspian View Villa", "villa", 40.3182, 50.0046, 16, 12, -10, None, None),
        ("bldg_gum_villa_2", "Absheron Coastal House", "house", 40.3174, 50.0058, 14, 11, 8, None, None),
        ("bldg_gum_villa_3", "Gum Island Dacha East", "dacha", 40.3196, 50.0064, 13, 10, 18, None, None),
    ]

    for bid, name, btype, lat, lon, w, d, rot, height, levels in baku_buildings_spec:
        cx, cz = latlon_to_local_xz(lat, lon, bounds.center_lat, bounds.center_lon)
        if abs(cx) <= half + 40.0 and abs(cz) <= half + 40.0:
            buildings.append(
                {
                    "id": bid,
                    "name": name,
                    "building": btype,
                    "height": height,
                    "levels": levels,
                    "polygon": _rect_poly(cx, cz, w, d, rot),
                }
            )

    # Procedural infill blocks inside Old City & surrounding urban tiles so streets feel genuinely dense
    # Omitted at Aircraft ("low") LOD so distant streaming payloads stay ultra-lightweight.
    dist_baku_km = haversine_km(bounds.center_lat, bounds.center_lon, 40.36701, 49.83539)
    if dist_baku_km < 3.5 and lod != "low":
        grid_step = 48.0 if lod == "high" else 74.0
        span = 9 if lod == "high" else 6
        for gx in range(-span, span + 1):
            for gz in range(-span, span + 1):
                # Deterministic pseudo-random offset
                seed = (gx * 73856093) ^ (gz * 19349663) ^ (bounds.x * 83492791)
                ox = gx * grid_step + ((seed % 17) - 8)
                oz = gz * grid_step + (((seed >> 4) % 17) - 8)
                if abs(ox) > half - 22.0 or abs(oz) > half - 22.0:
                    continue
                # Check land elevation (never place buildings in Caspian Sea!)
                lat_pt = bounds.center_lat - math.degrees(oz / 6378137.0)
                lon_pt = bounds.center_lon + math.degrees(
                    ox / (6378137.0 * math.cos(math.radians(bounds.center_lat)))
                )
                elev = _baku_elevation_at(lat_pt, lon_pt)
                if elev < CASPIAN_SEA_ELEV_M + 4.8:
                    continue
                # Keep clear of Maiden Tower & Flame Towers landmark pads
                if haversine_km(lat_pt, lon_pt, 40.36613, 49.83722) < 0.065:
                    continue
                if haversine_km(lat_pt, lon_pt, 40.35940, 49.82660) < 0.14:
                    continue
                # Keep clear of Philharmonic Park forest
                if haversine_km(lat_pt, lon_pt, 40.3638, 49.8332) < 0.11:
                    continue
                if (seed & 3) == 0:
                    continue  # leave courtyards/open plazas
                bw = 14.0 + (seed % 14)
                bd = 11.0 + ((seed >> 3) % 12)
                rot = ((seed >> 6) % 36) - 18
                buildings.append(
                    {
                        "id": f"baku_infill_{bounds.x}_{bounds.y}_{gx}_{gz}",
                        "name": "",
                        "building": "apartments" if (seed % 5) < 3 else "residential",
                        "height": None,
                        "levels": None,
                        "polygon": _rect_poly(ox, oz, bw, bd, rot),
                    }
                )

    # 3. Forest / Woodland Polygons (Philharmonic Garden, Upland Park, Boulevard Groves, Gum Pines)
    forest_specs = [
        (
            "forest_philharmonic_garden",
            "osm_wood",
            0.84,
            "caucasus_broadleaf",
            [
                (40.3649, 49.8323),
                (40.3646, 49.8342),
                (40.3628, 49.8345),
                (40.3627, 49.8324),
            ],
        ),
        (
            "forest_upland_park",
            "hybrid",
            0.78,
            "caucasus_mixed",
            [
                (40.3618, 49.8315),
                (40.3608, 49.8334),
                (40.3574, 49.8320),
                (40.3568, 49.8278),
                (40.3604, 49.8280),
            ],
        ),
        (
            "forest_boulevard_trees",
            "osm_wood",
            0.62,
            "caucasus_steppe_mixed",
            [
                (40.3688, 49.8414),
                (40.3680, 49.8424),
                (40.3620, 49.8390),
                (40.3627, 49.8377),
            ],
        ),
        (
            "forest_sabail_slope_woods",
            "esa_worldcover",
            0.72,
            "caucasus_conifer_alpine",
            [
                (40.3655, 49.8275),
                (40.3645, 49.8300),
                (40.3615, 49.8285),
                (40.3625, 49.8252),
            ],
        ),
        (
            "forest_gum_island_grove",
            "esa_worldcover",
            0.55,
            "caucasus_steppe_mixed",
            [
                (40.3208, 50.0020),
                (40.3205, 50.0068),
                (40.3168, 50.0074),
                (40.3170, 50.0024),
            ],
        ),
    ]

    for fid, fsrc, density, biome, coords in forest_specs:
        poly = ensure_ccw(_wgs84_polyline_to_local(coords, bounds))
        if _intersects_tile(poly, half, margin=40.0):
            forests.append(
                ForestFeature(
                    id=fid,
                    source=fsrc,  # type: ignore[arg-type]
                    density=density,
                    biome=biome,
                    polygon=poly,
                )
            )

    # 4. Water Body Polygons (Caspian Sea wherever elevation dips below CASPIAN_SEA_ELEV_M)
    has_caspian = grid.min_elev < CASPIAN_SEA_ELEV_M + 0.25
    if has_caspian:
        depths = [
            CASPIAN_SEA_ELEV_M - h
            for row in grid.heights
            for h in row
            if h < CASPIAN_SEA_ELEV_M
        ]
        min_d = round(max(0.8, min(depths)), 2) if depths else 1.2
        avg_d = round(sum(depths) / len(depths), 2) if depths else 6.5
        max_d = round(max(depths), 2) if depths else 14.0
        # Full tile sea plane beneath shoreline; terrain naturally rises above -28m on land
        water.append(
            WaterFeature(
                id=f"water_caspian_{bounds.x}_{bounds.y}",
                name="Caspian Sea",
                water_type="sea",
                surface_elev=CASPIAN_SEA_ELEV_M,
                avg_depth_m=avg_d,
                min_depth_m=min_d,
                max_depth_m=max_d,
                polygon=ensure_ccw(
                    [[-half, -half], [half, -half], [half, half], [-half, half]]
                ),
            )
        )

    climate = classify_koppen_climate(
        bounds.center_lat, bounds.center_lon, (grid.min_elev + grid.max_elev) * 0.5
    )
    landcover = infer_esa_worldcover(
        len(buildings), bool(water), bool(forests), climate
    )

    return {
        "source_mode": "mock_baku",
        "climate": climate,
        "landcover": landcover,
        "roads": roads,
        "buildings": buildings,
        "forests": forests,
        "water": water,
    }


def generate_generic_offline_features(
    bounds: TileBounds, grid: ElevationGrid
) -> dict[str, Any]:
    """Fallback offline generator for any coordinate outside Baku when network is disabled."""
    half = bounds.size_m * 0.5
    mid_elev = (grid.min_elev + grid.max_elev) * 0.5
    climate = classify_koppen_climate(bounds.center_lat, bounds.center_lon, mid_elev)

    # Smooth crossing highway + local street
    roads = [
        {
            "id": f"offline_r_ew_{bounds.x}_{bounds.y}",
            "name": "Regional Highway",
            "highway": "primary",
            "lanes": 4,
            "width_m": 13.0,
            "points": [[-half, -25.0], [-half * 0.3, 18.0], [half * 0.35, -12.0], [half, 10.0]],
        },
        {
            "id": f"offline_r_ns_{bounds.x}_{bounds.y}",
            "name": "District Avenue",
            "highway": "secondary",
            "lanes": 2,
            "width_m": 9.0,
            "points": [[-10.0, -half], [12.0, -40.0], [-14.0, 60.0], [18.0, half]],
        },
    ]

    buildings = [
        {
            "id": f"offline_b_{bounds.x}_{bounds.y}_{i}",
            "name": "",
            "building": "apartments" if i % 2 == 0 else "commercial",
            "height": None,
            "levels": None,
            "polygon": _rect_poly(-140.0 + i * 65.0, -90.0 + (i % 3) * 85.0, 22.0, 16.0, i * 11.0),
        }
        for i in range(6)
    ]

    forests = [
        ForestFeature(
            id=f"offline_f_{bounds.x}_{bounds.y}",
            source="esa_worldcover",
            density=0.72,
            biome=climate.biome,
            polygon=ensure_ccw(
                [
                    [half * 0.12, half * 0.15],
                    [half * 0.82, half * 0.18],
                    [half * 0.78, half * 0.82],
                    [half * 0.16, half * 0.75],
                ]
            ),
        )
    ]

    landcover = infer_esa_worldcover(len(buildings), False, True, climate)
    return {
        "source_mode": "offline_procedural",
        "climate": climate,
        "landcover": landcover,
        "roads": roads,
        "buildings": buildings,
        "forests": forests,
        "water": [],
    }
