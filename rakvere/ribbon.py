"""Teelindi generaator.

Sisend: trassi keskjoon (OSM) + DTM. Väljund: lokaalsetes koordinaatides OBJ,
kus on eraldi objektid sõidutee, äärekivi ja kõnnitee jaoks, nimetatud
Assetto Corsa pinnavõtmete järgi (``1ROAD_*``, ``1SETT_*``, ``1KERB_*``,
``1SIDEWALK_*``), ning keskjoone CSV pikiprofiiliga.

Sammud:
1. keskjoon ühtlaste jaamade kaupa (vaikimisi 1 m)
2. kerge XY silumine (Savitzky-Golay), et OSM-i nurgelised murdjooned
   muutuksid sõidetavaks kaareks
3. kõrgus DTM-ist (kolm punkti üle tee laiuse, keskmine)
4. pikiprofiili silumine Savitzky-Golay filtriga
5. ristprofiil: kahepoolne põikkalle, äärekivi esikülg + pealmine pind,
   kõnnitee
6. tükeldamine ~100 m objektideks (AC: max 65k tippu objekti kohta,
   lisaks parem nähtavuse kärpimine)

Ristmikud jäävad teadlikult Blenderis käsitsi õmmelda: lint tuvastab ja
raporteerib kohad, kus sisekurvi profiil iseendaga kattub.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter

from .geom2d import untangle

SURFACE_MATERIALS = {
    "ASPHALT": ("ROAD", "asfalt"),
    "SETT": ("SETT", "graniitsillutis"),
}
KERB_KEY, KERB_MTL = "KERB", "aarekivi"
WALK_KEY, WALK_MTL = "SIDEWALK", "konnitee"


@dataclass
class RibbonParams:
    station_m: float = 1.0
    xy_smooth_window_m: float = 15.0
    z_smooth_window_m: float = 41.0
    z_smooth_polyorder: int = 2
    width_smooth_window_m: float = 25.0
    lateral_step_m: float = 1.0
    crossfall: float = 0.025
    kerb_height_m: float = 0.12
    kerb_width_m: float = 0.3
    # äärekivi esikülg kaldpinnana (mitte vertikaalne): AC füüsikas jääb auto 12 cm
    # püstise astme taha kinni; 15 cm laiune kald (~40°) on üle sõidetav mõlemas suunas
    kerb_face_run_m: float = 0.15
    sidewalk_width_m: float = 2.0
    sidewalk_crossfall: float = 0.02
    chunk_length_m: float = 100.0
    uv_tile_m: float = 4.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "RibbonParams":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Centerline:
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z_raw: np.ndarray
    z: np.ndarray
    width: np.ndarray
    surface: list[str]
    name: list[str]
    closed: bool

    @property
    def length(self) -> float:
        return float(self.s[-1] + (self._closing_len() if self.closed else 0.0))

    def _closing_len(self) -> float:
        return float(np.hypot(self.x[0] - self.x[-1], self.y[0] - self.y[-1]))

    def grade(self, z: np.ndarray | None = None) -> np.ndarray:
        z = self.z if z is None else z
        if self.closed:
            dz = np.roll(z, -1) - z
            ds = np.hypot(np.roll(self.x, -1) - self.x, np.roll(self.y, -1) - self.y)
        else:
            dz = np.diff(z, append=z[-1])
            ds = np.hypot(np.diff(self.x, append=self.x[-1]), np.diff(self.y, append=self.y[-1]))
        return np.divide(dz, ds, out=np.zeros_like(dz), where=ds > 1e-9)


@dataclass
class RibbonResult:
    centerline: Centerline
    objects: dict[str, int] = field(default_factory=dict)  # nimi -> kolmnurkade arv
    fold_stations: list[float] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


# -----------------------------------------------------------------------------
# abifunktsioonid
# -----------------------------------------------------------------------------
def _odd_window(window_m: float, ds: float, n: int, polyorder: int) -> int:
    w = int(round(window_m / ds))
    w = max(w, polyorder + 2)
    if w % 2 == 0:
        w += 1
    max_w = n if n % 2 == 1 else n - 1
    return min(w, max_w)


def _resample(x, y, ds, closed, attrs=None):
    """Ühtlased jaamad kaare pikkuse järgi. ``attrs`` on lõigupõhised
    täisarvud (pikkus len(x)), mis kantakse üle lõigu lõpptipu järgi."""
    if closed:
        x = np.append(x, x[0])
        y = np.append(y, y[0])
        if attrs is not None:
            attrs = np.append(attrs, attrs[-1])
    seg = np.hypot(np.diff(x), np.diff(y))
    keep = np.concatenate([[True], seg > 1e-6])
    x, y = x[keep], y[keep]
    if attrs is not None:
        attrs = attrs[keep]
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    L = cum[-1]
    n = max(int(np.floor(L / ds)), 2)
    if closed:
        s = np.linspace(0.0, L, n, endpoint=False)
    else:
        s = np.linspace(0.0, L, n + 1)
    xs = np.interp(s, cum, x)
    ys = np.interp(s, cum, y)
    out_attr = None
    if attrs is not None:
        seg_idx = np.clip(np.searchsorted(cum, s, side="right"), 1, len(cum) - 1)
        out_attr = attrs[seg_idx]
    return s, xs, ys, out_attr, L


def build_centerline(x, y, leg_idx, legs, sampler, params: RibbonParams, closed: bool) -> Centerline:
    """x, y on LOKAALSED koordinaadid; sampler(x, y) tagastab lokaalse z."""
    ds = params.station_m
    mode = "wrap" if closed else "interp"
    s, xs, ys, k, _ = _resample(np.asarray(x, float), np.asarray(y, float), ds, closed, np.asarray(leg_idx))

    if params.xy_smooth_window_m > 0:
        w = _odd_window(params.xy_smooth_window_m, ds, len(xs), 3)
        xs = savgol_filter(xs, w, 3, mode=mode)
        ys = savgol_filter(ys, w, 3, mode=mode)
        # silumine muudab sammu veidi -> uuesti ühtlaseks
        s, xs, ys, k, _ = _resample(xs, ys, ds, closed, k)

    width = np.array([legs[i].width_m for i in k], dtype=float)
    if params.width_smooth_window_m > 0:
        size = max(int(round(params.width_smooth_window_m / ds)), 1)
        width = uniform_filter1d(width, size=size, mode="wrap" if closed else "nearest")

    tx, ty = _tangents(xs, ys, closed)
    nx, ny = -ty, tx
    off = 0.25 * width
    z_raw = (sampler(xs, ys) + sampler(xs + nx * off, ys + ny * off) + sampler(xs - nx * off, ys - ny * off)) / 3.0

    w = _odd_window(params.z_smooth_window_m, ds, len(z_raw), params.z_smooth_polyorder)
    z = savgol_filter(z_raw, w, params.z_smooth_polyorder, mode=mode)

    return Centerline(
        s=s, x=xs, y=ys, z_raw=z_raw, z=z, width=width,
        surface=[legs[i].surface for i in k], name=[legs[i].name for i in k], closed=closed,
    )


def _tangents(x, y, closed):
    if closed:
        dx = np.roll(x, -1) - np.roll(x, 1)
        dy = np.roll(y, -1) - np.roll(y, 1)
    else:
        dx = np.gradient(x)
        dy = np.gradient(y)
    L = np.hypot(dx, dy)
    L[L == 0] = 1.0
    return dx / L, dy / L


def cross_profile(width: float, p: RibbonParams, n_road: int):
    """Ristprofiil paremalt vasakule: (nihked, dz, osa) iga profiilipunkti kohta.

    ``osa[j]`` kirjeldab riba punktide j ja j+1 vahel: 'walk', 'kerb', 'face', 'road'.
    """
    hw = width / 2.0
    ze = -p.crossfall * hw
    kh, kw, sw, kf = p.kerb_height_m, p.kerb_width_m, p.sidewalk_width_m, p.kerb_face_run_m
    road_o = np.linspace(-hw, hw, n_road)
    road_dz = -p.crossfall * np.abs(road_o)

    o = [-(hw + kf + kw + sw), -(hw + kf + kw), -(hw + kf), -hw]
    dz = [ze + kh + sw * p.sidewalk_crossfall, ze + kh, ze + kh, ze]
    part = ["walk", "kerb", "face"]
    o += list(road_o[1:])
    dz += list(road_dz[1:])
    part += ["road"] * (n_road - 1)
    o += [hw + kf, hw + kf + kw, hw + kf + kw + sw]
    dz += [ze + kh, ze + kh, ze + kh + sw * p.sidewalk_crossfall]
    part += ["face", "kerb", "walk"]
    return np.array(o), np.array(dz), part


def build_ribbon(cl: Centerline, p: RibbonParams):
    """Tagastab (P[N, M, 3] tipud, UV[N, M, 2], profiili osad, jaamade voltide indeksid)."""
    n_road = int(np.ceil(cl.width.max() / p.lateral_step_m)) + 1
    n_road = max(n_road, 3)
    tx, ty = _tangents(cl.x, cl.y, cl.closed)
    nx, ny = -ty, tx
    N = len(cl.s)
    _, _, parts = cross_profile(float(cl.width[0]), p, n_road)
    M = len(parts) + 1
    P = np.empty((N, M, 3))
    UV = np.empty((N, M, 2))
    for i in range(N):
        o, dz, _ = cross_profile(float(cl.width[i]), p, n_road)
        P[i, :, 0] = cl.x[i] + o * nx[i]
        P[i, :, 1] = cl.y[i] + o * ny[i]
        P[i, :, 2] = cl.z[i] + dz
        prof = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(o), np.diff(dz)))])
        UV[i, :, 0] = prof / p.uv_tile_m
        UV[i, :, 1] = cl.s[i] / p.uv_tile_m

    # voldid: profiilipunkt liigub järgmises jaamas tagasi sõidusuuna suhtes (kitsa kurvi sisekülg).
    # Iga sellise profiiliveeru silmus lõigatakse ära (geom2d.untangle), muidu jääb kõnnitee
    # ja äärekivi tee peale risti ning auto jääb nurka kinni.
    nxt = np.arange(1, N + 1) % N if cl.closed else np.minimum(np.arange(1, N + 1), N - 1)

    def folds_of(P, eps=0.0):
        d = P[nxt, :, :2] - P[:, :, :2]
        along = d[..., 0] * tx[:, None] + d[..., 1] * ty[:, None]
        bad = along <= -eps  # eps > 0: kokku surutud (nullpikkusega) lõigud ei ole voldid
        if not cl.closed:
            bad[-1] = False
        return bad

    bad = folds_of(P)
    tang = np.column_stack([tx, ty])
    window = max(int(round(30.0 / p.station_m)), 4)
    for j in np.flatnonzero(bad.any(axis=0)):
        P[:, j, :], _ = untangle(P[:, j, :], tang, cl.closed, window)
    fold = np.flatnonzero(folds_of(P, 1e-6).any(axis=1))
    return P, UV, parts, fold


def _chunks(cl: Centerline, p: RibbonParams):
    """Jaamade vahemikud [a, b] (b kaasa arvatud), katkestus ka pinnavahetusel."""
    N = len(cl.s)
    per = max(int(round(p.chunk_length_m / p.station_m)), 2)
    last = N if cl.closed else N - 1  # viimane quad i -> i+1
    out = []
    a = 0
    for i in range(1, last + 1):
        at_end = i == last
        surf_change = i < N and cl.surface[i] != cl.surface[i - 1]
        if at_end or surf_change or (i - a) >= per:
            out.append((a, i))
            a = i
    return out


def write_ribbon_obj(cl: Centerline, p: RibbonParams, out_obj: Path) -> RibbonResult:
    P, UV, parts, fold = build_ribbon(cl, p)
    N, M, _ = P.shape
    mtl_lines = []
    for key, mtl in list(SURFACE_MATERIALS.values()) + [(KERB_KEY, KERB_MTL), (WALK_KEY, WALK_MTL)]:
        mtl_lines.append(f"newmtl {mtl}\nKd 0.5 0.5 0.5\n")
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    out_obj.with_suffix(".mtl").write_text("\n".join(mtl_lines), encoding="utf-8")

    part_cols = {
        "road": [j for j, q in enumerate(parts) if q == "road"],
        "kerb": [j for j, q in enumerate(parts) if q in ("kerb", "face")],
        "walk": [j for j, q in enumerate(parts) if q == "walk"],
    }
    objects: dict[str, int] = {}
    vbase = 0
    with open(out_obj, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Rakvere teelint lokaalses nullpunktis (+X ida, +Y põhi, +Z üles)\n")
        f.write(f"mtllib {out_obj.with_suffix('.mtl').name}\n")
        for ci, (a, b) in enumerate(_chunks(cl, p)):
            rows = [i % N for i in range(a, b + 1)]
            surf = cl.surface[a]
            for part, cols in part_cols.items():
                if part == "road":
                    key, mtl = SURFACE_MATERIALS.get(surf, SURFACE_MATERIALS["ASPHALT"])
                elif part == "kerb":
                    key, mtl = KERB_KEY, KERB_MTL
                else:
                    key, mtl = WALK_KEY, WALK_MTL
                name = f"1{key}_{ci:03d}"
                # selle osa profiilipunktid (järjestikused veerud)
                jcols = sorted(set(cols) | {c + 1 for c in cols})
                jmap = {j: k for k, j in enumerate(jcols)}
                R, C = len(rows), len(jcols)
                f.write(f"o {name}\nusemtl {mtl}\n")
                pts = P[np.ix_(rows, jcols)].reshape(-1, 3)
                uvs = UV[np.ix_(rows, jcols)].reshape(-1, 2)
                if cl.closed and b >= N:
                    # ringi sulgemisel jätka v koordinaati katkestuseta
                    uvs = uvs.reshape(R, C, 2)
                    uvs[-1, :, 1] = (cl.s[-1] + (cl.s[1] - cl.s[0])) / p.uv_tile_m
                    uvs = uvs.reshape(-1, 2)
                np.savetxt(f, pts, fmt="v %.4f %.4f %.4f")
                np.savetxt(f, uvs, fmt="vt %.5f %.5f")
                faces = []
                for r in range(R - 1):
                    for j in cols:
                        c0, c1 = jmap[j], jmap[j + 1]
                        v00 = vbase + r * C + c0 + 1
                        v01 = vbase + r * C + c1 + 1
                        v10 = vbase + (r + 1) * C + c0 + 1
                        v11 = vbase + (r + 1) * C + c1 + 1
                        # (i,j)->(i+1,j)->(i+1,j+1)->(i,j+1): normaal üles (t x n = +z)
                        faces.append((v00, v10, v11, v01))
                fa = np.repeat(np.asarray(faces, dtype=np.int64), 2, axis=1)
                np.savetxt(f, fa, fmt="f %d/%d %d/%d %d/%d %d/%d")
                vbase += R * C
                objects[name] = 2 * len(faces)

    g_raw, g = cl.grade(cl.z_raw), cl.grade()
    surf_len: dict[str, float] = {}
    for sname in set(cl.surface):
        surf_len[sname] = float(sum(1 for q in cl.surface if q == sname) * p.station_m)
    stats = {
        "length_m": round(cl.length, 1),
        "stations": int(N),
        "z_min_m": round(float(cl.z.min()), 2),
        "z_max_m": round(float(cl.z.max()), 2),
        "max_grade_raw_pct": round(float(np.abs(g_raw).max() * 100), 2),
        "max_grade_smooth_pct": round(float(np.abs(g).max() * 100), 2),
        "surface_length_m": {k: round(v, 1) for k, v in sorted(surf_len.items())},
        "objects": len(objects),
        "triangles": int(sum(objects.values())),
        "fold_station_count": int(len(fold)),
    }
    return RibbonResult(centerline=cl, objects=objects, fold_stations=[float(cl.s[i]) for i in fold], stats=stats)


def write_centerline_csv(cl: Centerline, out_csv: Path) -> None:
    g = cl.grade()
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["s_m", "x", "y", "z_raw", "z", "grade_pct", "width_m", "surface", "street"])
        for i in range(len(cl.s)):
            w.writerow([
                f"{cl.s[i]:.2f}", f"{cl.x[i]:.3f}", f"{cl.y[i]:.3f}", f"{cl.z_raw[i]:.3f}",
                f"{cl.z[i]:.3f}", f"{g[i] * 100:.2f}", f"{cl.width[i]:.2f}", cl.surface[i], cl.name[i],
            ])


def group_folds(fold_s: list[float], gap_m: float = 5.0) -> list[tuple[float, float]]:
    """Voltide jaamad vahemikeks (raportiks)."""
    out: list[list[float]] = []
    for s in sorted(fold_s):
        if out and s - out[-1][1] <= gap_m:
            out[-1][1] = s
        else:
            out.append([s, s])
    return [tuple(x) for x in out]
