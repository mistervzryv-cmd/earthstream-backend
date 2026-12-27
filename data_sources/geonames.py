"""GeoNames (cities >= 15,000 pop), neighborhoods, and global Natural Earth macro skyline catalog."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from config import settings
from geo_utils import haversine_km
from models import CityRecord, LocateResponse, MacroHorizonItem

logger = logging.getLogger(__name__)


# Curated GeoNames-aligned global & Azerbaijan catalog (>= 15,000 pop).
# Automatically expanded if `data/cities15000.txt` is downloaded from GeoNames.
BUNDLED_CITIES: list[CityRecord] = [
    # Azerbaijan & Caucasus
    CityRecord(geoname_id=587084, name="Baku", country="AZ", lat=40.37767, lon=49.89201, population=2303000, elevation_m=-18.0, is_coastal=True),
    CityRecord(geoname_id=584923, name="Sumqayit", country="AZ", lat=40.58972, lon=49.66861, population=345300, elevation_m=-20.0, is_coastal=True),
    CityRecord(geoname_id=586523, name="Ganja", country="AZ", lat=40.68278, lon=46.36056, population=335600, elevation_m=408.0, is_coastal=False),
    CityRecord(geoname_id=585170, name="Lankaran", country="AZ", lat=38.75428, lon=48.85062, population=52950, elevation_m=-20.0, is_coastal=True),
    CityRecord(geoname_id=585046, name="Mingachevir", country="AZ", lat=40.76395, lon=47.05953, population=106100, elevation_m=54.0, is_coastal=False),
    CityRecord(geoname_id=585349, name="Quba", country="AZ", lat=41.36108, lon=48.51341, population=38100, elevation_m=600.0, is_coastal=False),
    CityRecord(geoname_id=585258, name="Shamakhi", country="AZ", lat=40.63141, lon=48.64137, population=39600, elevation_m=709.0, is_coastal=False),
    CityRecord(geoname_id=585156, name="Shirvan", country="AZ", lat=39.93778, lon=48.92900, population=87400, elevation_m=-8.0, is_coastal=False),
    CityRecord(geoname_id=587116, name="Khirdalan", country="AZ", lat=40.44808, lon=49.75502, population=100900, elevation_m=58.0, is_coastal=False),
    CityRecord(geoname_id=587070, name="Mardakan", country="AZ", lat=40.49182, lon=50.14292, population=24300, elevation_m=-12.0, is_coastal=True),
    CityRecord(geoname_id=586258, name="Gobustan", country="AZ", lat=40.08238, lon=49.41205, population=16800, elevation_m=15.0, is_coastal=True),
    CityRecord(geoname_id=586950, name="Gabala", country="AZ", lat=40.98139, lon=47.84583, population=18000, elevation_m=783.0, is_coastal=False),
    CityRecord(geoname_id=585240, name="Sheki", country="AZ", lat=41.19194, lon=47.17056, population=68400, elevation_m=632.0, is_coastal=False),
    CityRecord(geoname_id=611717, name="Tbilisi", country="GE", lat=41.69411, lon=44.83368, population=1180000, elevation_m=450.0, is_coastal=False),
    # Major Global Cities for instant world teleport & search
    CityRecord(geoname_id=745044, name="Istanbul", country="TR", lat=41.01384, lon=28.94966, population=15460000, elevation_m=40.0, is_coastal=True),
    CityRecord(geoname_id=2643743, name="London", country="GB", lat=51.50740, lon=-0.12780, population=8961989, elevation_m=11.0, is_coastal=False),
    CityRecord(geoname_id=2988507, name="Paris", country="FR", lat=48.85661, lon=2.35222, population=2138551, elevation_m=35.0, is_coastal=False),
    CityRecord(geoname_id=1850147, name="Tokyo", country="JP", lat=35.67620, lon=139.65030, population=13960000, elevation_m=40.0, is_coastal=True),
    CityRecord(geoname_id=5128581, name="New York", country="US", lat=40.71280, lon=-74.00600, population=8804190, elevation_m=10.0, is_coastal=True),
    CityRecord(geoname_id=292223, name="Dubai", country="AE", lat=25.19720, lon=55.27440, population=3331420, elevation_m=5.0, is_coastal=True),
    CityRecord(geoname_id=2950159, name="Berlin", country="DE", lat=52.52000, lon=13.40500, population=3645000, elevation_m=34.0, is_coastal=False),
    CityRecord(geoname_id=3169070, name="Rome", country="IT", lat=41.90278, lon=12.49637, population=2873000, elevation_m=21.0, is_coastal=False),
    CityRecord(geoname_id=5391959, name="San Francisco", country="US", lat=37.77493, lon=-122.41942, population=873965, elevation_m=16.0, is_coastal=True),
    CityRecord(geoname_id=2147714, name="Sydney", country="AU", lat=-33.86882, lon=151.20929, population=5312000, elevation_m=19.0, is_coastal=True),
    CityRecord(geoname_id=1835848, name="Seoul", country="KR", lat=37.56654, lon=126.97797, population=9776000, elevation_m=38.0, is_coastal=False),
    CityRecord(geoname_id=2657896, name="Zurich", country="CH", lat=47.37689, lon=8.54169, population=421878, elevation_m=408.0, is_coastal=False),
    CityRecord(geoname_id=2759794, name="Amsterdam", country="NL", lat=52.36757, lon=4.90414, population=872680, elevation_m=2.0, is_coastal=True),
    CityRecord(geoname_id=3117735, name="Madrid", country="ES", lat=40.41678, lon=-3.70379, population=3223000, elevation_m=667.0, is_coastal=False),
    CityRecord(geoname_id=3451190, name="Rio de Janeiro", country="BR", lat=-22.90685, lon=-43.17290, population=6748000, elevation_m=11.0, is_coastal=True),
]

# Fine-grained local neighborhoods / districts for crisp HUD location labels
NEIGHBORHOODS: list[tuple[str, str, str, float, float, float]] = [
    ("Icherisheher (Old City)", "Baku", "AZ", 40.36701, 49.83539, 1.2),
    ("Upland Park / Flame Towers", "Baku", "AZ", 40.35940, 49.82660, 1.1),
    ("Seaside Boulevard", "Baku", "AZ", 40.36650, 49.84150, 1.5),
    ("Port Baku / White City", "Baku", "AZ", 40.37650, 49.86550, 2.2),
    ("Gum Island (Qum Adasi)", "Baku", "AZ", 40.31850, 50.00500, 3.0),
    ("Caspian Bay", "Baku", "AZ", 40.34500, 49.90000, 5.5),
    ("Westminster / Trafalgar", "London", "GB", 51.50740, -0.12780, 2.2),
    ("City of London", "London", "GB", 51.51360, -0.08900, 2.0),
    ("Canary Wharf", "London", "GB", 51.50540, -0.02350, 2.0),
    ("Shibuya / Harajuku", "Tokyo", "JP", 35.67620, 139.65030, 3.0),
    ("Shinjuku", "Tokyo", "JP", 35.68950, 139.69170, 2.5),
    ("Lower Manhattan", "New York", "US", 40.71280, -74.00600, 2.8),
    ("Midtown Manhattan", "New York", "US", 40.75490, -73.98400, 2.8),
    ("Sultanahmet / Historic Peninsula", "Istanbul", "TR", 41.00820, 28.97840, 3.0),
    ("Downtown Dubai", "Dubai", "AE", 25.19720, 55.27440, 3.0),
]


# Iconic landmarks, skyline clusters, islands, and mountain peaks for HorizonHLOD (/macro_layer)
MACRO_HORIZON_CATALOG: list[MacroHorizonItem] = [
    # Baku / Caspian / Caucasus
    MacroHorizonItem(id="macro_flame_towers", kind="landmark_tower", name="Flame Towers", lat=40.35940, lon=49.82660, base_elev_m=48.0, height_m=182.0, radius_m=46.0, silhouette="flame_trio", color_rgb=[68, 132, 198], emissive_night=True),
    MacroHorizonItem(id="macro_baku_tv_tower", kind="landmark_tower", name="Baku TV Tower", lat=40.35140, lon=49.82350, base_elev_m=132.0, height_m=310.0, radius_m=24.0, silhouette="tower_spire", color_rgb=[210, 214, 222], emissive_night=True),
    MacroHorizonItem(id="macro_socar_tower", kind="landmark_tower", name="SOCAR Tower", lat=40.39820, lon=49.87460, base_elev_m=12.0, height_m=209.0, radius_m=34.0, silhouette="tower_spire", color_rgb=[95, 148, 195], emissive_night=True),
    MacroHorizonItem(id="macro_crescent_bay", kind="landmark_tower", name="Crescent Bay Hotel & City", lat=40.37360, lon=49.85880, base_elev_m=-25.0, height_m=166.0, radius_m=85.0, silhouette="skyline_cluster", color_rgb=[145, 178, 212], emissive_night=True),
    MacroHorizonItem(id="macro_port_baku", kind="city_cluster", name="Port Baku & White City Skyline", lat=40.37650, lon=49.86550, base_elev_m=-22.0, height_m=135.0, radius_m=420.0, silhouette="skyline_cluster", color_rgb=[214, 198, 174], emissive_night=True),
    MacroHorizonItem(id="macro_icherisheher_ridge", kind="city_cluster", name="Icherisheher & Sabail Old City", lat=40.36701, lon=49.83539, base_elev_m=-10.0, height_m=45.0, radius_m=360.0, silhouette="dome_mass", color_rgb=[219, 197, 160], emissive_night=True),
    MacroHorizonItem(id="macro_crystal_hall", kind="city_cluster", name="Baku Crystal Hall & Flag Square", lat=40.34420, lon=49.85020, base_elev_m=-26.0, height_m=62.0, radius_m=180.0, silhouette="dome_mass", color_rgb=[185, 206, 232], emissive_night=True),
    MacroHorizonItem(id="macro_gum_island", kind="island_mass", name="Gum Island (Qum Adasi)", lat=40.31850, lon=50.00500, base_elev_m=-27.0, height_m=14.0, radius_m=950.0, silhouette="dome_mass", color_rgb=[198, 182, 148], emissive_night=False),
    MacroHorizonItem(id="macro_boyuk_zira", kind="island_mass", name="Boyuk Zira (Nargin) Island", lat=40.29520, lon=49.91820, base_elev_m=-27.0, height_m=22.0, radius_m=720.0, silhouette="ridge_peak", color_rgb=[182, 168, 142], emissive_night=False),
    MacroHorizonItem(id="macro_lokbatan_ridge", kind="mountain_peak", name="Lokbatan & Yasamal Escarpment", lat=40.33200, lon=49.73500, base_elev_m=40.0, height_m=240.0, radius_m=2400.0, silhouette="ridge_peak", color_rgb=[156, 146, 134], snow_cap=False),
    MacroHorizonItem(id="macro_kirmaki_hills", kind="mountain_peak", name="Kirmaki & Yanardag Ridge", lat=40.50150, lon=49.89120, base_elev_m=25.0, height_m=195.0, radius_m=2100.0, silhouette="ridge_peak", color_rgb=[164, 152, 136], snow_cap=False),
    MacroHorizonItem(id="macro_sumqayit_cluster", kind="city_cluster", name="Sumqayit Industrial & Coastal Skyline", lat=40.58972, lon=49.66861, base_elev_m=-18.0, height_m=75.0, radius_m=1600.0, silhouette="skyline_cluster", color_rgb=[178, 180, 184], emissive_night=True),
    MacroHorizonItem(id="macro_gobustan_mesa", kind="mountain_peak", name="Gobustan Boyukdash Mesa", lat=40.11120, lon=49.38120, base_elev_m=50.0, height_m=390.0, radius_m=3200.0, silhouette="ridge_peak", color_rgb=[168, 150, 128], snow_cap=False),
    MacroHorizonItem(id="macro_dibrar_peak", kind="mountain_peak", name="Greater Caucasus Foothills (Dibrar)", lat=40.89000, lon=49.02000, base_elev_m=450.0, height_m=2205.0, radius_m=7000.0, silhouette="ridge_peak", color_rgb=[122, 134, 150], snow_cap=True),
    # London Horizon Landmarks
    MacroHorizonItem(id="macro_london_shard", kind="landmark_tower", name="The Shard", lat=51.50450, lon=-0.08650, base_elev_m=8.0, height_m=310.0, radius_m=45.0, silhouette="tower_spire", color_rgb=[152, 182, 210], emissive_night=True),
    MacroHorizonItem(id="macro_london_city", kind="city_cluster", name="City of London Skyline", lat=51.51450, lon=-0.08250, base_elev_m=12.0, height_m=278.0, radius_m=520.0, silhouette="skyline_cluster", color_rgb=[145, 168, 196], emissive_night=True),
    MacroHorizonItem(id="macro_london_canary", kind="city_cluster", name="Canary Wharf Towers", lat=51.50540, lon=-0.02350, base_elev_m=6.0, height_m=235.0, radius_m=480.0, silhouette="skyline_cluster", color_rgb=[148, 174, 202], emissive_night=True),
    # Tokyo Horizon Landmarks
    MacroHorizonItem(id="macro_tokyo_skytree", kind="landmark_tower", name="Tokyo Skytree", lat=35.71006, lon=139.81070, base_elev_m=5.0, height_m=634.0, radius_m=60.0, silhouette="tower_spire", color_rgb=[190, 208, 224], emissive_night=True),
    MacroHorizonItem(id="macro_tokyo_shinjuku", kind="city_cluster", name="Shinjuku Skyscrapers", lat=35.68950, lon=139.69171, base_elev_m=36.0, height_m=243.0, radius_m=650.0, silhouette="skyline_cluster", color_rgb=[164, 182, 204], emissive_night=True),
    MacroHorizonItem(id="macro_mount_fuji", kind="mountain_peak", name="Mount Fuji", lat=35.36060, lon=138.72740, base_elev_m=600.0, height_m=3776.0, radius_m=14000.0, silhouette="ridge_peak", color_rgb=[118, 134, 158], snow_cap=True),
    # Global icons (Paris / NYC / Dubai)
    MacroHorizonItem(id="macro_paris_eiffel", kind="landmark_tower", name="Eiffel Tower", lat=48.85837, lon=2.29448, base_elev_m=33.0, height_m=330.0, radius_m=65.0, silhouette="tower_spire", color_rgb=[142, 132, 122], emissive_night=True),
    MacroHorizonItem(id="macro_nyc_midtown", kind="city_cluster", name="Midtown Manhattan", lat=40.75490, lon=-73.98400, base_elev_m=15.0, height_m=443.0, radius_m=950.0, silhouette="skyline_cluster", color_rgb=[152, 172, 198], emissive_night=True),
    MacroHorizonItem(id="macro_dubai_burj", kind="landmark_tower", name="Burj Khalifa", lat=25.19720, lon=55.27440, base_elev_m=6.0, height_m=828.0, radius_m=80.0, silhouette="tower_spire", color_rgb=[182, 208, 228], emissive_night=True),
]


class GeoNamesIndex:
    """Loads GeoNames cities15000.txt if available, otherwise serves the bundled global catalog."""

    def __init__(self, geonames_path: Optional[Path] = None) -> None:
        self._cities: list[CityRecord] = list(BUNDLED_CITIES)
        path = geonames_path or settings.geonames_file_path
        if path.exists():
            self._load_geonames_tsv(path)

    def _load_geonames_tsv(self, path: Path) -> None:
        loaded = 0
        seen = {c.geoname_id for c in self._cities}
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 16:
                        continue
                    gid = int(parts[0])
                    pop = int(parts[14] or 0)
                    if pop < 15000 or gid in seen:
                        continue
                    elev = float(parts[15]) if parts[15] else 0.0
                    self._cities.append(
                        CityRecord(
                            geoname_id=gid,
                            name=parts[1],
                            country=parts[8],
                            lat=float(parts[4]),
                            lon=float(parts[5]),
                            population=pop,
                            elevation_m=elev,
                            is_coastal=elev <= 25.0,
                        )
                    )
                    seen.add(gid)
                    loaded += 1
            logger.info("Loaded %d cities from GeoNames TSV %s", loaded, path)
        except Exception as exc:
            logger.warning("Failed to parse GeoNames TSV %s: %s", path, exc)

    def search(self, query: str = "", limit: int = 20) -> list[CityRecord]:
        q = query.strip().lower()
        matches = (
            [c for c in self._cities if q in c.name.lower() or q == c.country.lower()]
            if q
            else list(self._cities)
        )
        matches.sort(key=lambda c: c.population, reverse=True)
        return matches[:limit]

    def locate(self, lat: float, lon: float) -> LocateResponse:
        """Reverse-geocode nearest GeoNames city & known neighborhood for HUD clarity."""
        best_hood = ""
        best_hood_dist = float("inf")
        best_hood_city = ""
        best_hood_cc = ""
        for h_name, h_city, h_cc, h_lat, h_lon, h_rad in NEIGHBORHOODS:
            d = haversine_km(lat, lon, h_lat, h_lon)
            if d <= h_rad and d < best_hood_dist:
                best_hood = h_name
                best_hood_dist = d
                best_hood_city = h_city
                best_hood_cc = h_cc

        nearest = min(self._cities, key=lambda c: haversine_km(lat, lon, c.lat, c.lon))
        dist_km = round(haversine_km(lat, lon, nearest.lat, nearest.lon), 1)

        if best_hood:
            label = f"{best_hood}, {best_hood_city} ({best_hood_cc})"
            return LocateResponse(
                lat=round(lat, 6),
                lon=round(lon, 6),
                nearest_city=best_hood_city,
                country=best_hood_cc,
                neighborhood=best_hood,
                distance_km=round(best_hood_dist, 2),
                label=label,
            )

        if dist_km <= 25.0:
            label = f"{nearest.name}, {nearest.country} ({dist_km:.1f} km)"
        else:
            label = f"Near {nearest.name}, {nearest.country} ({dist_km:.0f} km)"
        return LocateResponse(
            lat=round(lat, 6),
            lon=round(lon, 6),
            nearest_city=nearest.name,
            country=nearest.country,
            neighborhood="",
            distance_km=dist_km,
            label=label,
        )

    def nearby_cities(self, lat: float, lon: float, radius_km: float = 150.0) -> list[CityRecord]:
        out = [(haversine_km(lat, lon, c.lat, c.lon), c) for c in self._cities]
        out = [(d, c) for d, c in out if d <= radius_km]
        out.sort(key=lambda pair: pair[0])
        return [c for _, c in out]

    def get_macro_items(
        self, lat: float, lon: float, radius_km: float = 50.0
    ) -> list[MacroHorizonItem]:
        """Collect distant city clusters, mountain peaks, and iconic high-rises within radius_km."""
        items: list[MacroHorizonItem] = []
        seen_ids: set[str] = set()

        for item in MACRO_HORIZON_CATALOG:
            dist = haversine_km(lat, lon, item.lat, item.lon)
            effective_radius = radius_km * (2.4 if item.kind == "mountain_peak" else 1.0)
            if dist <= effective_radius:
                items.append(item)
                seen_ids.add(item.id)

        for city in self.nearby_cities(lat, lon, radius_km=radius_km):
            cid = f"macro_city_{city.geoname_id}"
            if cid in seen_ids or city.name in ("Baku", "Sumqayit", "London", "Tokyo"):
                continue
            height_m = min(180.0, max(24.0, (city.population ** 0.32) * 1.4))
            radius_m = min(2200.0, max(280.0, (city.population ** 0.42) * 4.0))
            items.append(
                MacroHorizonItem(
                    id=cid,
                    kind="city_cluster",
                    name=f"{city.name} Skyline",
                    lat=city.lat,
                    lon=city.lon,
                    base_elev_m=city.elevation_m,
                    height_m=round(height_m, 1),
                    radius_m=round(radius_m, 1),
                    silhouette="skyline_cluster",
                    color_rgb=[188, 182, 172],
                    emissive_night=True,
                )
            )
            seen_ids.add(cid)

        return items


geonames_index = GeoNamesIndex()
