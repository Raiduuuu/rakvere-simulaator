import json

import numpy as np
import pytest

from rakvere.coords import Origin, detect_axis_swap, normalize_en, origin_from_points, save_origin_once, wgs84_to_lest
from rakvere.cli import Project


def test_wgs84_to_lest_is_easting_northing():
    e, n = wgs84_to_lest(26.3555, 59.3464)  # Rakvere
    assert 600_000 < e < 700_000
    assert 6_500_000 < n < 6_700_000


def test_axis_swap_detection():
    e = np.array([633800.0, 633900.0])
    n = np.array([6581000.0, 6581100.0])
    assert detect_axis_swap(e, n) is False
    assert detect_axis_swap(n, e) is True
    ee, nn = normalize_en(n, e)
    assert np.allclose(ee, e) and np.allclose(nn, n)
    with pytest.raises(ValueError):
        detect_axis_swap(np.array([12.0]), np.array([-40.0]))  # juba nihutatud


def test_float64_precision_roundtrip():
    o = Origin(633830.0, 6581070.0, 80.0)
    e = np.array([633830.0 + 0.0011])
    n = np.array([6581070.0 - 512.3456])
    x, y = o.to_local(e, n)
    assert abs(float(x[0]) - 0.0011) < 1e-9
    ee, nn = o.to_world(x, y)
    assert abs(float(nn[0] - n[0])) < 1e-9
    # float32 lokaalselt on endiselt alla mm
    assert abs(float(np.float32(y[0])) - float(y[0])) < 1e-4


def test_origin_locked_once(tmp_path):
    p = tmp_path / "origin.json"
    a = save_origin_once(Origin(633830.0, 6581070.0, 80.0), p)
    b = save_origin_once(Origin(1.0, 2.0, 3.0), p)
    assert (b.x0_easting, b.y0_northing, b.z0_elevation) == (a.x0_easting, a.y0_northing, a.z0_elevation)
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["crs"] == "EPSG:3301" and "wgs84_reference" in d


def test_origin_from_points_snaps():
    o = origin_from_points([633514.4, 634143.2], [6580489.1, 6581651.9], z0=80.0, snap_m=10.0)
    assert o.x0_easting % 10 == 0 and o.y0_northing % 10 == 0


def test_real_route_builds_closed_loop(project):
    prj = Project(project)
    r = prj.route()
    assert r.closed
    # päris OSM geomeetria järgi ~2,07 km
    assert 2000 < r.length_m < 2150
    names = [n for n, _, _ in r.summary()]
    assert names == ["Pikk", "Tõusu", "Vallikraavi", "Kreutzwaldi", "Tallinna"]
    surf = {n: s for n, s, _ in r.summary()}
    assert surf["Pikk"] == "SETT" and surf["Tõusu"] == "ASPHALT"
    # Tõusu põhjaosa on ühesuunaline vastu meie sõidusuunda
    assert any("4594390" in w for w in r.warnings)
    assert not any("highway=pedestrian" in w or "highway=footway" in w for w in r.warnings)


def test_reverse_direction_has_no_oneway_conflict(project):
    """Vastupidine suund: Vallikraavi läänepoolne haru (4077729) + Tõusu lõunasuunas."""
    prj = Project(project)
    legs = prj.config["legs"]
    rev = []
    for leg in reversed(legs):
        rev.append({**leg, "from": leg["to"], "to": leg["from"]})
    # Vallikraavi põhjaosas vaheta idapoolne haru läänepoolse vastu ja
    # Kreutzwaldi lühike ühenduslõik lisa ette
    out = []
    for leg in rev:
        if leg["way"] == 4578135:
            out.append({**leg, "to": 20257649})
            out.append({"way": 326226389, "from": 20257649, "to": 20436047, "name": "Kreutzwaldi", "surface": "ASPHALT", "width_m": 7.0})
        elif leg["way"] == 4077730:
            out.append({**leg, "way": 4077729, "from": 20436047, "to": 20257648})
        else:
            out.append(leg)
    from rakvere.route import build_route, load_osm_ways
    r = build_route({**prj.config, "legs": out}, load_osm_ways(project / prj.config["osm_file"]))
    assert r.warnings == []
    assert 2000 < r.length_m < 2150


def test_bbox_uses_route_plus_buffer(project):
    prj = Project(project)
    r = prj.route()
    e, n, _ = r.polyline()
    bb = prj.bbox(r)
    assert bb[0] == pytest.approx(e.min() - 150.0)
    assert bb[3] == pytest.approx(n.max() + 150.0)
    # oluliselt väiksem kui 1,2 x 1,2 km fikseeritud ruut
    assert (bb[2] - bb[0]) * (bb[3] - bb[1]) < 1200 * 1200
