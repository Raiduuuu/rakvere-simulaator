import numpy as np
import laspy
import rasterio
from rasterio.transform import from_origin

from rakvere import lidar, lod2, rasters
from rakvere.cli import Project, cmd_prepare
from rakvere.coords import Origin

from conftest import terrain, write_tile

ORIGIN = Origin(633830.0, 6581070.0, 80.0)
BBOX = (633514.0, 6580489.0, 634143.0, 6581651.0)


# --- DTM -------------------------------------------------------------------
def test_dtm_tiles_merge_and_sample(dtm_tiles, tmp_path):
    out = rasters.merge_clip(dtm_tiles, BBOX, tmp_path / "dtm.tif", resolution=1.0)
    with rasterio.open(out) as src:
        b = src.bounds
        assert b.left <= BBOX[0] + 1 and b.right >= BBOX[2] - 1
        assert b.bottom <= BBOX[1] + 1 and b.top >= BBOX[3] - 1
        z = src.read(1)
        assert not np.any(z == src.nodata), "lehtede vahele jäi auk"
    hs = rasters.HeightSampler(out)
    e = np.array([633600.3, 633899.7, 633900.2, 634100.0])  # ka lehe piiril
    n = np.array([6580600.0, 6581100.4, 6581099.6, 6581600.0])
    assert np.allclose(hs(e, n), terrain(e, n), atol=0.02)


def test_dtm_obj_normals_up(dtm_tiles, tmp_path):
    out = rasters.merge_clip(dtm_tiles, (633800, 6581000, 633820, 6581020), tmp_path / "d.tif", resolution=1.0)
    nv, nq = rasters.export_dtm_obj(out, ORIGIN, tmp_path / "d.obj")
    assert nv == 400 and nq == 19 * 19
    V, F = _read_obj(tmp_path / "d.obj")
    assert np.all(np.abs(V[:, :2]) < 100)  # lokaalne
    nz = _face_normals(V, F)[:, 2]
    assert np.all(nz > 0)


# --- ortofoto ----------------------------------------------------------------
def test_ortho_16bit_scaled_not_wrapped():
    a = np.zeros((3, 4, 4), dtype=np.uint16)
    a[0] = 4000
    a[1] = 30000
    a[2] = 60000
    out = rasters.to_uint8(a)
    assert out.dtype == np.uint8
    # järjestus säilib (astype(uint8) annaks 4000%256=160, 30000%256=48, ...)
    assert out[0, 0, 0] < out[1, 0, 0] < out[2, 0, 0]
    u8 = np.full((3, 2, 2), 77, dtype=np.uint8)
    assert np.array_equal(rasters.to_uint8(u8), u8)


def test_ortho_png_export(tmp_path):
    p = tmp_path / "o.tif"
    data = (np.random.default_rng(0).integers(0, 4095, (3, 64, 64))).astype(np.uint16)
    with rasterio.open(p, "w", driver="GTiff", width=64, height=64, count=3, dtype="uint16",
                       crs="EPSG:3301", transform=from_origin(633800, 6581064, 0.25, 0.25)) as d:
        d.write(data)
    b = rasters.export_ortho_png(p, tmp_path / "o.png", max_px=32)
    from PIL import Image
    im = Image.open(tmp_path / "o.png")
    assert im.size == (32, 32) and im.mode == "RGB"
    assert b[0] == 633800


# --- LiDAR -------------------------------------------------------------------
def _write_laz(path, e, n, z, cls, swap=False):
    h = laspy.LasHeader(point_format=3, version="1.2")
    h.scales = np.array([0.01, 0.01, 0.01])
    if swap:
        h.offsets = np.array([6581000.0, 633000.0, 0.0])
    else:
        h.offsets = np.array([633000.0, 6581000.0, 0.0])
    las = laspy.LasData(h)
    las.x, las.y = (n, e) if swap else (e, n)
    las.z = z
    las.classification = cls
    las.intensity = np.arange(len(e), dtype=np.uint16)
    las.write(path)


def test_laz_tiles_clip_shift_ground_and_axis_swap(tmp_path):
    rng = np.random.default_rng(1)
    e1 = rng.uniform(633500, 633900, 5000)
    n1 = rng.uniform(6580400, 6581000, 5000)
    e2 = rng.uniform(633900, 634300, 5000)
    n2 = rng.uniform(6581000, 6581700, 5000)
    z1, z2 = terrain(e1, n1), terrain(e2, n2)
    c1 = rng.choice([1, 2], 5000).astype(np.uint8)
    c2 = rng.choice([1, 2, 6], 5000).astype(np.uint8)
    _write_laz(tmp_path / "a.laz", e1, n1, z1, c1)
    _write_laz(tmp_path / "b.laz", e2, n2, z2, c2, swap=True)  # (N, E) järjekord
    _write_laz(tmp_path / "far.laz", e1 + 50_000, n1, z1, c1)  # väljaspool

    n_out = lidar.process_laz_tiles(sorted(tmp_path.glob("*.laz")), ORIGIN, BBOX, tmp_path / "out", ply_every=1)
    inside = lambda e, n: (e >= BBOX[0]) & (e <= BBOX[2]) & (n >= BBOX[1]) & (n <= BBOX[3])
    exp = int((inside(e1, n1) & (c1 == 2)).sum() + (inside(e2, n2) & (c2 == 2)).sum())
    assert n_out == exp

    las = laspy.read(tmp_path / "out" / "lidar_ground_local.laz")
    assert np.all(las.classification == 2)
    assert np.abs(las.x).max() < 700 and np.abs(las.y).max() < 700
    # punkt läbi lokaalse raami tagasi -> maastikufunktsioon peab klappima (1 cm skaala)
    e, n = ORIGIN.to_world(np.asarray(las.x), np.asarray(las.y))
    assert np.allclose(np.asarray(las.z) + 80.0, terrain(e, n), atol=0.02)
    ply = lidar.read_ply_xyz(tmp_path / "out" / "lidar_ground_local.ply")
    assert ply.shape == (exp, 3)


# --- LOD2 --------------------------------------------------------------------
GML = """<?xml version="1.0" encoding="UTF-8"?>
<core:CityModel xmlns:core="http://www.opengis.net/citygml/2.0" xmlns:bldg="http://www.opengis.net/citygml/building/2.0" xmlns:gml="http://www.opengis.net/gml">
{buildings}
</core:CityModel>"""

BLDG = """<core:cityObjectMember><bldg:Building gml:id="{id}">
<bldg:boundedBy><bldg:RoofSurface><bldg:lod2MultiSurface><gml:MultiSurface><gml:surfaceMember><gml:Polygon><gml:exterior><gml:LinearRing>
<gml:posList srsDimension="3">{roof}</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember></gml:MultiSurface></bldg:lod2MultiSurface></bldg:RoofSurface></bldg:boundedBy>
<bldg:boundedBy><bldg:GroundSurface><bldg:lod2MultiSurface><gml:MultiSurface><gml:surfaceMember><gml:Polygon><gml:exterior><gml:LinearRing>
<gml:posList srsDimension="3">{ground}</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember></gml:MultiSurface></bldg:lod2MultiSurface></bldg:GroundSurface></bldg:boundedBy>
</bldg:Building></core:cityObjectMember>"""


def _ring(e, n, z, swap):
    pts = [(e, n), (e + 10, n), (e + 10, n + 8), (e, n + 8), (e, n)]
    return " ".join(f"{b} {a} {z}" if swap else f"{a} {b} {z}" for a, b in pts)


def test_citygml_axis_swap_and_clip(tmp_path):
    for swap in (False, True):
        bl = BLDG.format(id="in_1", roof=_ring(633830, 6581070, 92.0, swap), ground=_ring(633830, 6581070, 82.0, swap))
        bl += BLDG.format(id="out_1", roof=_ring(640000, 6590000, 92.0, swap), ground=_ring(640000, 6590000, 82.0, swap))
        p = tmp_path / f"b{swap}.gml"
        p.write_text(GML.format(buildings=bl), encoding="utf-8")
        out = tmp_path / f"b{swap}.obj"
        assert lod2.process_citygml([p], ORIGIN, BBOX, out) == 1
        V, F = _read_obj(out)
        assert len(F) == 1  # põrand jäeti ära
        assert np.allclose(V.min(axis=0), [0, 0, 12.0]) and np.allclose(V.max(axis=0), [10, 8, 12.0])


def test_lod2_obj_yup_detected(tmp_path):
    # Y-up eksport: (E, Z, -N)
    lines = ["o maja"]
    for e, n in [(633830, 6581070), (633840, 6581070), (633840, 6581078)]:
        lines.append(f"v {e} 85.0 {-n}")
    lines.append("f 1 2 3")
    p = tmp_path / "yup.obj"
    p.write_text("\n".join(lines) + "\n")
    lod2.process_lod2_obj(p, ORIGIN, BBOX, tmp_path / "yup_local.obj")
    V, F = _read_obj(tmp_path / "yup_local.obj")
    assert np.allclose(V[0], [0, 0, 5.0]) and np.allclose(V[2], [10, 8, 5.0])


def test_lod2_obj_already_shifted_rejected(tmp_path):
    p = tmp_path / "s.obj"
    p.write_text("v 1 2 3\nv 4 5 6\nv 7 8 9\nf 1 2 3\n")
    import pytest
    with pytest.raises(ValueError, match="nihutatud"):
        lod2.process_lod2_obj(p, ORIGIN, BBOX, tmp_path / "s_local.obj")


# --- terviklik prepare ---------------------------------------------------------
def test_prepare_end_to_end(project, dtm_tiles):
    prj = Project(project)
    cmd_prepare(prj)
    assert (project / "out" / "dtm_local.obj").exists()
    assert (project / "origin.json").exists()


# --- abi -----------------------------------------------------------------------
def _read_obj(path):
    V, F = [], []
    for line in open(path, encoding="utf-8"):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return np.array(V), F


def _face_normals(V, F):
    out = []
    for f in F:
        a, b, c = V[f[0]], V[f[1]], V[f[2]]
        nrm = np.cross(b - a, c - a)
        out.append(nrm / np.linalg.norm(nrm))
    return np.array(out)


def test_ortho_merge_ycbcr_jpeg_source(tmp_path):
    """MaRu madallennu orto on JPEG/YCbCr GeoTIFF; väljund peab siiski õnnestuma."""
    paths = []
    for i, left in enumerate((633000.0, 633100.0)):
        p = tmp_path / f"o{i}.tif"
        data = np.random.default_rng(i).integers(0, 255, (3, 256, 256)).astype(np.uint8)
        with rasterio.open(p, "w", driver="GTiff", width=256, height=256, count=3, dtype="uint8",
                           crs="EPSG:3301", transform=from_origin(left, 6581100, 100 / 256, 100 / 256),
                           compress="JPEG", photometric="YCBCR", tiled=True) as d:
            d.write(data)
        paths.append(p)
    out = rasters.merge_clip(paths, (633050, 6581020, 633150, 6581080), tmp_path / "m.tif")
    with rasterio.open(out) as s:
        assert s.count == 3 and s.dtypes[0] == "uint8"
        assert abs(s.bounds.left - 633050) < 0.5 and abs(s.bounds.right - 633150) < 0.5


# --- puud LiDAR-ist ---------------------------------------------------------------
def test_trees_from_lidar(tmp_path):
    from rakvere import trees

    rng = np.random.default_rng(1)
    flat = lambda e, n: np.full(np.shape(e), 80.0)  # noqa: E731
    pts = []
    # kaks puud: 12 m (raadius ~4) ja 7 m (raadius ~2,5); üks maja (klass 6), maapind
    for (ce, cn, h, r) in ((633810.0, 6581040.0, 12.0, 4.0), (633835.0, 6581060.0, 7.0, 2.5)):
        k = 4000
        a = rng.uniform(0, 2 * np.pi, k)
        d = r * np.sqrt(rng.uniform(0, 1, k))
        dome = h - (h * 0.4) * (d / r) ** 2
        pts.append((ce + d * np.cos(a), cn + d * np.sin(a), 80.0 + dome, np.full(k, 5)))
    me, mn = np.meshgrid(np.arange(633850.0, 633860.0, 0.5), np.arange(6581020.0, 6581030.0, 0.5))
    pts.append((me.ravel(), mn.ravel(), np.full(me.size, 89.0), np.full(me.size, 6)))
    ge, gn = np.meshgrid(np.arange(633800.0, 633870.0, 1.0), np.arange(6581000.0, 6581080.0, 1.0))
    pts.append((ge.ravel(), gn.ravel(), np.full(ge.size, 80.0), np.full(ge.size, 2)))
    e, n, z, c = (np.concatenate(v) for v in zip(*pts))
    _write_laz(tmp_path / "a.laz", e, n, z, c)

    n_trees = trees.export_trees([tmp_path / "a.laz"], (633800, 6581000, 633870, 6581080), ORIGIN, flat,
                                 tmp_path / "trees_local.csv")
    rows = np.loadtxt(tmp_path / "trees_local.csv", delimiter=",", skiprows=1, ndmin=2)
    assert n_trees == 2 == len(rows), rows
    rows = rows[np.argsort(-rows[:, 3])]
    big, small = rows
    assert abs(big[0] - (633810 - ORIGIN.x0_easting)) < 1.5 and abs(big[1] - (6581040 - ORIGIN.y0_northing)) < 1.5
    assert 11.0 < big[3] <= 12.1 and 2.5 <= big[4] <= 5.5
    assert 6.0 < small[3] <= 7.1 and small[4] < big[4]
    assert abs(big[2] - 0.0) < 1e-6  # maapind 80 m = Z0


def test_osm_objects_to_local():
    from rakvere import osm_features
    from rakvere.coords import Origin, lest_to_wgs84

    o = Origin(x0_easting=633830.0, y0_northing=6581070.0, z0_elevation=80.0)
    lon, lat = lest_to_wgs84([633840.0, 633850.0], [6581080.0, 6581070.0])
    data = {"elements": [
        {"type": "node", "lat": lat[0], "lon": lon[0], "tags": {"highway": "street_lamp"}},
        {"type": "node", "lat": lat[1], "lon": lon[1], "tags": {"traffic_sign": "EE:331", "maxspeed": "30"}},
        {"type": "node", "lat": lat[1], "lon": lon[1], "tags": {"shop": "bakery"}},
        {"type": "way", "tags": {"footway": "crossing", "highway": "footway"},
         "geometry": [{"lat": lat[0], "lon": lon[0]}, {"lat": lat[1], "lon": lon[1]}]},
        {"type": "way", "tags": {"barrier": "fence"}, "geometry": [{"lat": lat[0], "lon": lon[0]}]},
    ]}
    loc = osm_features.to_local(data, o)
    kinds = [p["kind"] for p in loc["points"]]
    assert kinds == ["lamp", "sign"]
    assert abs(loc["points"][0]["x"] - 10) < 0.05 and abs(loc["points"][0]["y"] - 10) < 0.05
    assert [ln["kind"] for ln in loc["lines"]] == ["crossing", "fence"]
    q = osm_features.overpass_query(osm_features.bbox_to_wgs((633700, 6580500, 634300, 6581700)))
    assert "street_lamp" in q and "59.3" in q and "26.3" in q


def test_ac_surfaces_ini():
    import configparser
    from pathlib import Path

    ini = configparser.ConfigParser()
    ini.optionxform = str
    ini.read(Path(__file__).resolve().parent.parent / "config" / "ac" / "surfaces.ini", encoding="utf-8")
    secs = ini.sections()
    assert secs == [f"SURFACE_{i}" for i in range(len(secs))]  # järjest, lünkadeta
    keys = [ini[s]["KEY"] for s in secs]
    assert set(keys) == {"ROAD", "SETT", "KERB", "SIDEWALK", "GRASS"}
    assert not any(a != b and b.startswith(a) for a in keys for b in keys)  # eesliidete kokkupõrge
    for s in secs:
        sl = float(ini[s]["SIN_LENGTH"])
        assert sl == 0 or sl >= 0.25, (s, sl)  # 333 Hz füüsika
    valid = {ini[s]["KEY"]: ini[s]["IS_VALID_TRACK"] for s in secs}
    assert valid["SIDEWALK"] == "0" and valid["GRASS"] == "0" and valid["SETT"] == "1"
