# EarthStream 1:1 Roblox Backend

FastAPI tile streaming backend for **TerraStream [1:1 Earth]** in Roblox Studio.
Aggregates open-source geospatial data (**OpenFreeMap/OSM**, **Overture Maps Buildings**, **Mapzen Terrarium Elevation**, **ESA WorldCover 2021**, **Köppen–Geiger Climate**, and **GeoNames**) with SQLite caching and Mapzen hillshaded 2D atlas compositing.

## One-Click Cloud Deploy (Render Free Tier)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/mistervzryv-cmd/earthstream-backend)

After deploying, copy your live service URL (e.g., `https://earthstream-backend.onrender.com`) into `ReplicatedStorage/EarthStream/Config.lua`:

```lua
Config.BACKEND_URL = "https://earthstream-backend.onrender.com"
```

Then verify **Game Settings → Security → Allow HTTP Requests** is ON and click **File → Publish to Roblox**.
