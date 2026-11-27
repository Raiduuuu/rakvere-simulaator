import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parent.parent


def terrain(e, n):
    """Sünteetiline maastik: kalle + Vallimäe-laadne küngas + mm-müra."""
    e = np.asarray(e, float)
    n = np.asarray(n, float)
    hill = 18.0 * np.exp(-(((e - 633700.0) / 160.0) ** 2 + ((n - 6580900.0) / 220.0) ** 2))
    return 75.0 + 0.004 * (n - 6580500.0) + hill


def write_tile(path: Path, left: float, top: float, w: int, h: int, res: float, fn=terrain, dtype="float32", nodata=-9999.0):
    cols = np.arange(w) + 0.5
    rows = np.arange(h) + 0.5
    cc, rr = np.meshgrid(cols, rows)
    e = left + cc * res
    n = top - rr * res
    z = fn(e, n).astype(dtype)
    with rasterio.open(
        path, "w", driver="GTiff", width=w, height=h, count=1, dtype=dtype,
        crs="EPSG:3301", transform=from_origin(left, top, res, res), nodata=nodata,
    ) as dst:
        dst.write(z, 1)
    return path


@pytest.fixture
def project(tmp_path):
    """Ajutine projektikaust päris trassi ja OSM andmetega."""
    (tmp_path / "config").mkdir()
    (tmp_path / "data" / "osm").mkdir(parents=True)
    (tmp_path / "data" / "osm" / "route_ways.json").write_text(
        (ROOT / "data" / "osm" / "route_ways.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    cfg = json.loads((ROOT / "config" / "route.json").read_text(encoding="utf-8"))
    (tmp_path / "config" / "route.json").write_text(json.dumps(cfg), encoding="utf-8")
    for d in ("dtm", "orto", "lidar", "lod2"):
        (tmp_path / "raw" / d).mkdir(parents=True)
    return tmp_path


@pytest.fixture
def dtm_tiles(project):
    """Neli 1 m DTM lehte (2x2), mis koos katavad trassi ala."""
    d = project / "raw" / "dtm"
    paths = []
    for i, left in enumerate((633400.0, 633900.0)):
        for j, top in enumerate((6581800.0, 6581100.0)):
            paths.append(write_tile(d / f"dtm_{i}{j}.tif", left, top, 500, 700, 1.0))
    return paths
