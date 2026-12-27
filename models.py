"""Pydantic models defining the clean JSON contract between FastAPI and Roblox Luau."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


LODLevel = Literal["high", "medium", "low"]
ArchStyle = Literal["caucasus_middle_east", "europe", "modern_metro", "default"]


class ClimateInfo(BaseModel):
    koppen: str = Field(..., description="Köppen-Geiger climate code (e.g. BSk, Cfa, Cfb, Dfc)")
    name: str
    biome: str
    snow_line_m: float
    tree_line_m: float
    ground_material: str
    steep_material: str = "Rock"
    arid_factor: float = Field(0.0, ge=0.0, le=1.0)


class ElevationGrid(BaseModel):
    rows: int
    cols: int
    min_x: float
    max_x: float
    min_z: float
    max_z: float
    min_elev: float
    max_elev: float
    # Row-major heights[r][c] in meters: r=0 is North (min_z), r=rows-1 is South (max_z)
    # c=0 is West (min_x), c=cols-1 is East (max_x)
    heights: list[list[float]]


class IntersectionNode(BaseModel):
    x: float
    z: float
    y: float
    radius_m: float
    degree: int


class RoadFeature(BaseModel):
    id: str
    name: str = ""
    highway: str = "residential"
    lanes: int = 2
    width_m: float = 7.0
    oneway: bool = False
    bridge: bool = False
    # Spline-smoothed local points: [x_east_m, z_south_m, y_elev_m]
    points: list[list[float]]
    intersections: list[IntersectionNode] = Field(default_factory=list)


class BuildingFeature(BaseModel):
    id: str
    name: str = ""
    building: str = "yes"
    building_subtype: str = ""
    arch_style: ArchStyle = "default"
    height_m: float
    height_source: Literal["explicit", "levels", "override", "estimated"] = "estimated"
    levels: int
    base_elev: float
    center_lat: float
    center_lon: float
    roof_shape: str = ""
    roof_color: str = ""
    roof_material: str = ""
    roof_height_m: float | None = None
    facade_color: str = ""
    facade_material: str = ""
    # Footprint polygon in local meters: [[x_east_m, z_south_m], ...] (CCW winding)
    polygon: list[list[float]]


class ForestFeature(BaseModel):
    id: str
    source: Literal["osm_wood", "esa_worldcover", "hybrid"] = "osm_wood"
    density: float = Field(0.7, ge=0.05, le=1.0)
    biome: str = "caucasus_mixed"
    polygon: list[list[float]]


class WaterFeature(BaseModel):
    id: str
    name: str = ""
    water_type: Literal["sea", "lake", "river", "harbor", "wetland"] = "sea"
    surface_elev: float = 0.0
    avg_depth_m: float = 5.0
    min_depth_m: float = 1.0
    max_depth_m: float = 12.0
    polygon: list[list[float]]


class TileSourcesReport(BaseModel):
    terrain: str
    osm: str
    buildings: str
    landcover: str


class TileResponse(BaseModel):
    tile_id: str
    zoom: int
    x: int
    y: int
    lod: LODLevel = "high"
    center_lat: float
    center_lon: float
    size_m: float
    source_mode: str
    sources_used: TileSourcesReport
    landcover: str
    # Optional NxN ESA WorldCover 2021 class IDs aligned with elevation_grid (10=tree, 50=urban, 80=water, etc.)
    landcover_grid: list[list[int]] = Field(default_factory=list)
    climate: ClimateInfo
    elevation_grid: ElevationGrid
    roads: list[RoadFeature]
    buildings: list[BuildingFeature]
    forests: list[ForestFeature]
    water: list[WaterFeature]


class MacroHorizonItem(BaseModel):
    id: str
    kind: Literal["city_cluster", "mountain_peak", "landmark_tower", "island_mass"]
    name: str
    lat: float
    lon: float
    base_elev_m: float
    height_m: float
    radius_m: float
    silhouette: Literal["flame_trio", "tower_spire", "skyline_cluster", "ridge_peak", "dome_mass"]
    color_rgb: list[int]
    emissive_night: bool = False
    snow_cap: bool = False


class MacroLayerResponse(BaseModel):
    origin_lat: float
    origin_lon: float
    radius_km: float
    items: list[MacroHorizonItem]


class CityRecord(BaseModel):
    geoname_id: int
    name: str
    country: str
    lat: float
    lon: float
    population: int
    elevation_m: float = 0.0
    is_coastal: bool = False


class LocateResponse(BaseModel):
    lat: float
    lon: float
    nearest_city: str
    country: str
    neighborhood: str = ""
    distance_km: float
    label: str
