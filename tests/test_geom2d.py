import numpy as np

from rakvere import ribbon
from rakvere.geom2d import untangle

from test_data_layers import _face_normals, _read_obj
from test_ribbon import _L


def _rounded_square(L=60.0, r=3.0, ds=1.0):
    """Vastupäeva ruut ümarate nurkadega (raadius r) -> (xy, tangent)."""
    pts = []
    corners = [(L - r, r, -90), (L - r, L - r, 0), (r, L - r, 90), (r, r, 180)]
    for cx, cy, a0 in corners:
        for a in np.linspace(a0, a0 + 90, 8, endpoint=False):
            pts.append((cx + r * np.cos(np.radians(a)), cy + r * np.sin(np.radians(a))))
        a1 = np.radians(a0 + 90)
        p0 = np.array([cx + r * np.cos(a1), cy + r * np.sin(a1)])
        t = np.array([-np.sin(a1), np.cos(a1)])
        for s in np.arange(0, L - 2 * r, ds):
            pts.append(tuple(p0 + s * t))
    xy = np.array(pts)
    d = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
    t = d / np.linalg.norm(d, axis=1)[:, None]
    return xy, t


def test_untangle_cuts_inner_corner_loop():
    xy, t = _rounded_square()
    n = np.column_stack([-t[:, 1], t[:, 0]])  # vasak = sisekülg (vastupäeva)
    off = xy + 6.0 * n
    z = np.arange(len(xy), dtype=float)[:, None]
    P = np.hstack([off, z])
    along = ((np.roll(P[:, :2], -1, 0) - P[:, :2]) * t).sum(1)
    assert (along <= 0).sum() > 0  # enne: silmused
    Q, fixed = untangle(P, t, closed=True, window=30)
    assert fixed == 4
    along = ((np.roll(Q[:, :2], -1, 0) - Q[:, :2]) * t).sum(1)
    assert along.min() > -1e-6
    # sisenurk on ruudu nurgast 6 m kaugusel mõlemas suunas (u. (6, 6), (54, 6) ...)
    for cx, cy in ((6, 6), (54, 6), (54, 54), (6, 54)):
        assert np.min(np.hypot(Q[:, 0] - cx, Q[:, 1] - cy)) < 0.3
    # pikad sirged lõigud jäävad samaks
    assert np.allclose(Q[20:30, :2], P[20:30, :2])


def test_untangle_leaves_gentle_curve_alone():
    a = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    xy = 50 * np.column_stack([np.cos(a), np.sin(a)])
    t = np.column_stack([-np.sin(a), np.cos(a)])
    P = xy * (44 / 50)
    Q, fixed = untangle(P, t, closed=True)
    assert fixed == 0 and np.array_equal(P, Q)


def test_ribbon_sharp_corner_has_no_folds(tmp_path):
    xy, _ = _rounded_square(L=80.0, r=4.0)
    k = np.zeros(len(xy), dtype=int)
    p = ribbon.RibbonParams()
    cl = ribbon.build_centerline(xy[:, 0], xy[:, 1], k, [_L("A", "ASPHALT", 7.0)],
                                 lambda a, b: np.zeros(np.shape(a)), p, closed=True)
    res = ribbon.write_ribbon_obj(cl, p, tmp_path / "c.obj")
    assert res.fold_stations == []
    V, F = _read_obj(tmp_path / "c.obj")
    nrm = _face_normals(V, F)
    ok = np.isfinite(nrm).all(axis=1) & (np.linalg.norm(nrm, axis=1) > 0.5)
    assert np.all(nrm[ok, 2] > -1e-6), "ükski pind ei tohi olla tagurpidi (volt)"
