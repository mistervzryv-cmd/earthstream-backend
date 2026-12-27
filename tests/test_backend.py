"""End-to-end tests for the FastAPI EarthStream backend (live open data + offline Baku fixtures)."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402

client = TestClient(app)


def test_health_and_locate() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["data_mode"] == "live"

    loc_baku = client.get("/locate", params={"lat": 40.36701, "lon": 49.83539}).json()
    assert "Baku" in loc_baku["label"]
    loc_london = client.get("/locate", params={"lat": 51.5074, "lon": -0.1278}).json()
    assert "London" in loc_london["label"]


def test_baku_offline_fixture_mode() -> None:
    resp = client.get(
        "/tile",
        params={"lat": 40.36701, "lon": 49.83539, "zoom": 15, "lod": "high", "mode": "always"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["source_mode"] == "mock_baku"
    assert data["climate"]["koppen"] == "BSk"
    assert len(data["roads"]) >= 3
    assert len(data["buildings"]) >= 10
    assert any(b["id"] == "override_icherisheher_courtyard" for b in data["buildings"])


def test_live_baku_tile() -> None:
    resp = client.get(
        "/tile",
        params={"lat": 40.36701, "lon": 49.83539, "zoom": 15, "lod": "high", "mode": "live"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["source_mode"].startswith("live")
    assert "LIVE" in data["sources_used"]["terrain"]
    assert "LIVE" in data["sources_used"]["osm"]
    assert "LIVE" in data["sources_used"]["buildings"]
    assert "LIVE" in data["sources_used"]["landcover"]
    assert len(data["roads"]) >= 10
    assert len(data["buildings"]) >= 30
    assert len(data["landcover_grid"]) == 17
    assert data["elevation_grid"]["min_elev"] > -60.0  # Despiked (no -351m SRTM pit!)


def test_live_london_tile() -> None:
    resp = client.get(
        "/tile",
        params={"lat": 51.5074, "lon": -0.1278, "zoom": 15, "lod": "high", "mode": "live"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["source_mode"].startswith("live")
    assert data["climate"]["koppen"] == "Cfb"
    assert any(b["arch_style"] == "europe" for b in data["buildings"])
    assert len(data["roads"]) >= 10
    assert len(data["buildings"]) >= 30


def test_macro_layer_baku_and_london() -> None:
    baku_m = client.get("/macro_layer", params={"lat": 40.3185, "lon": 50.0050, "radius_km": 50}).json()
    assert any(i["name"] == "Flame Towers" for i in baku_m["items"])
    london_m = client.get("/macro_layer", params={"lat": 51.5074, "lon": -0.1278, "radius_km": 50}).json()
    assert any(i["name"] == "The Shard" for i in london_m["items"])
