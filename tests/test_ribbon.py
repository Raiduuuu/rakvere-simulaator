import json

import numpy as np

from rakvere import ribbon
from rakvere.cli import Project, cmd_prepare, cmd_ribbon
from rakvere.route import Leg

from test_data_layers import _face_normals, _read_obj


class _L:
    def __init__(self, name, surface, width):
        self.name, self.surface, self.width_m = name, surface, width


def _straight(noise=0.0, slope=0.05, L=300.0):
    x = np.linspace(0, L, 31)
    y = np.zeros_like(x)
    k = np.zeros(len(x), dtype=int)
    rng = np.random.default_rng(3)

    def sampler(xx, yy):
        return slope * np.asarray(xx) + noise * rng.standard_normal(np.shape(xx))

    return x, y, k, sampler


def test_straight_slope_preserved_and_noise_smoothed():
    x, y, k, s = _straight(noise=0.05)
    p = ribbon.RibbonParams()
    cl = ribbon.build_centerline(x, y, k, [_L("A", "ASPHALT", 6.0)], s, p, closed=False)
    g = cl.grade()[30:-30]
    assert np.allclose(g, 0.05, atol=0.01)
    assert np.std(np.diff(cl.z)) < 0.2 * np.std(np.diff(cl.z_raw))


def test_cross_profile_shape():
    p = ribbon.RibbonParams()
    o, dz, part = ribbon.cross_profile(6.0, p, 7)
    assert len(o) == len(part) + 1
    assert np.isclose(o.min(), -(3 + 0.3 + 2.0)) and np.isclose(o.max(), 3 + 0.3 + 2.0)
    road = [i for i, q in enumerate(part) if q == "road"]
    # tee keskel kõrgeim (kahepoolne kalle)
    mid = np.argmin(np.abs(o))
    assert dz[mid] == max(dz[road[0]: road[-1] + 2])
    # äärekivi pealmine pind on 12 cm üle teeserva
    edge = road[0]
    assert np.isclose(dz[edge - 1] - dz[edge], 0.12)


def test_ribbon_obj_faces_point_up_and_kerb_faces_inward(tmp_path):
    x, y, k, s = _straight()
    p = ribbon.RibbonParams()
    cl = ribbon.build_centerline(x, y, k, [_L("A", "ASPHALT", 6.0)], s, p, closed=False)
    res = ribbon.write_ribbon_obj(cl, p, tmp_path / "r.obj")
    assert any(n.startswith("1ROAD_") for n in res.objects)
    assert any(n.startswith("1KERB_") for n in res.objects)
    assert any(n.startswith("1SIDEWALK_") for n in res.objects)
    V, F = _read_obj(tmp_path / "r.obj")
    nrm = _face_normals(V, F)
    horiz = np.abs(nrm[:, 2]) > 0.5
    assert np.all(nrm[horiz, 2] > 0), "horisontaalsed tahud peavad näitama üles"
    # vertikaalsed äärekivi esiküljed näitavad tee keskjoone poole (y=0)
    vert = ~horiz
    centers = np.array([V[f].mean(axis=0) for f in F])
    assert vert.sum() > 0
    assert np.all(np.sign(nrm[vert, 1]) == -np.sign(centers[vert, 1]))


def test_surface_change_splits_objects(tmp_path):
    x = np.linspace(0, 200, 21)
    y = np.zeros_like(x)
    k = (x > 100).astype(int)
    legs = [_L("Pikk", "SETT", 5.0), _L("Tõusu", "ASPHALT", 6.0)]
    p = ribbon.RibbonParams()
    cl = ribbon.build_centerline(x, y, k, legs, lambda a, b: np.zeros(np.shape(a)), p, closed=False)
    res = ribbon.write_ribbon_obj(cl, p, tmp_path / "r.obj")
    assert any(n.startswith("1SETT_") for n in res.objects)
    assert any(n.startswith("1ROAD_") for n in res.objects)
    assert res.stats["surface_length_m"]["SETT"] > 90


def test_closed_circle_wraps_seamlessly(tmp_path):
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    R = 100.0
    x, y = R * np.cos(t), R * np.sin(t)
    k = np.zeros(len(x), dtype=int)
    p = ribbon.RibbonParams()
    sampler = lambda a, b: 3.0 * np.sin(np.arctan2(b, a))  # sile ringprofiil
    cl = ribbon.build_centerline(x, y, k, [_L("A", "ASPHALT", 6.0)], sampler, p, closed=True)
    assert abs(cl.length - 2 * np.pi * R) < 2.0
    # z jätkub ringi sulgemisel ilma hüppeta
    assert abs(cl.z[0] - cl.z[-1]) < 0.05
    res = ribbon.write_ribbon_obj(cl, p, tmp_path / "c.obj")
    assert res.fold_stations == []
    V, F = _read_obj(tmp_path / "c.obj")
    nrm = _face_normals(V, F)
    assert np.all(nrm[np.abs(nrm[:, 2]) > 0.5, 2] > 0)


def test_full_pipeline_on_real_route(project, dtm_tiles):
    prj = Project(project)
    cmd_prepare(prj)
    res = cmd_ribbon(prj)
    st = json.loads((project / "out" / "teelint_stats.json").read_text(encoding="utf-8"))
    assert 2000 < st["length_m"] < 2150
    assert st["max_grade_smooth_pct"] <= st["max_grade_raw_pct"]
    assert set(st["surface_length_m"]) == {"SETT", "ASPHALT"}
    # AC: ükski objekt ei tohi ületada 65k tippu (kolmnurkade järgi hinnang)
    assert max(res.objects.values()) < 60_000
    V, F = _read_obj(project / "out" / "teelint_local.obj")
    assert np.isfinite(V).all()
    assert np.abs(V[:, :2]).max() < 800  # lokaalne raam
    # lint istub DTM-i peal (sünteetilise maastiku järgi) +-0.5 m
    from conftest import terrain
    o = prj.origin()
    cl = res.centerline
    e, n = o.to_world(cl.x, cl.y)
    assert np.abs(cl.z + o.z0_elevation - terrain(e, n)).max() < 0.5
