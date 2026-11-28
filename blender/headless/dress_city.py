"""Linna välimus ilma fotodeta: katused (kivi/plekk/eterniit/bituumen), seintele krohv + aknad, puud LiDAR-ist.

    blender -b rakvere.blend -P blender/headless/dress_city.py -- --out <torustiku out> \
        --textures <kaust> --save rakvere.blend [--tex-res 1024]

* LOD2 hooned (MaRu, materjal LOD2_Sein), mida küpsetus pole peitnud:
  - katused (LOD2_Katus või iga ülespoole vaatav kaldpind): protseduuriline kivi-, plekk-,
    eterniit- või (lamekatusel) bituumenkatus, juhuslik hoone nime järgi -> ``katus_<tüüp>_<nr>``,
    UV piki räästast ja mööda kallet (ROOF_TILE_M);
  - hoone tüüp kuju järgi: kirik/torn (kõrge, kitsas, kaldkatus), paneelmaja (>= 12 m, lame
    katus), puitmaja (<= 9 m, kitsas, kaldkatus; ~2/3 neist), muidu krohvitud kivimaja;
  - seinad lõigatakse esimese korruse kõrguselt: all sokkel + uks + aknad
    (``fassaad_<tüüp>_<värv>_all``), üleval korduvad korrused (``..._yla``).
* Puud: out/trees_local.csv (x, y, z, h, r) -> üks mesh ``Puud/puud`` (tüvi + võra),
  välja jäetakse puud, mille tüvi on tee peal või hoone sees.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

from _common import get_collection, log, mesh_objects, save, script_args  # noqa: E402
from track_ac import _noise, _normal_from_height, save_png, textured_material  # noqa: E402

WALL_MAT, ROOF_MAT, BASE_MAT = "LOD2_Sein", "LOD2_Katus", "LOD2_Pohi"
PLASTER = [  # sRGB
    (0.88, 0.79, 0.58),  # ooker
    (0.93, 0.89, 0.76),  # kreem
    (0.87, 0.87, 0.85),  # valkjashall
    (0.86, 0.72, 0.64),  # roosakas
    (0.76, 0.81, 0.73),  # kahvaturoheline
    (0.80, 0.74, 0.66),  # beež
]
WOOD = [(0.86, 0.73, 0.40), (0.56, 0.66, 0.52), (0.60, 0.33, 0.25), (0.72, 0.74, 0.73), (0.86, 0.83, 0.73)]
PANEL = [(0.80, 0.79, 0.76), (0.74, 0.69, 0.62)]
CHURCH = [(0.94, 0.93, 0.90)]
UPPER_STOREYS = 3
# tüüp: laius (m) akna kohta, korruse kõrgus, akende arv tekstuuril, värvid
TYPES = {
    "krohv": dict(bay=4.2, storey=3.2, bays=3, colors=PLASTER),
    "puit": dict(bay=3.6, storey=2.9, bays=3, colors=WOOD),
    "paneel": dict(bay=3.3, storey=2.8, bays=4, colors=PANEL),
    "kirik": dict(bay=5.0, storey=7.0, bays=2, colors=CHURCH),
}


# --- fassaaditekstuurid -----------------------------------------------------------
def facade_texture(kind: str, color, ground: bool, n: int, rng, blank: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Fassaaditekstuur. ground=True: üks korrus (n x n/4, sokkel + uks), muidu UPPER_STOREYS korrust (n x n).
    blank=True: külg-/tagasein ilma akende ja usteta (ainult krohv/laudis, sokkel, määrdumine).

    Pildi rida 0 = ülaserv; u kordub horisontaalselt (laius = bays * bay)."""
    T = TYPES[kind]
    bay, storey, bays = T["bay"], T["storey"], T["bays"]
    W = bays * bay
    ns = 1 if ground or kind == "kirik" else UPPER_STOREYS
    if kind == "kirik":
        ns = 2
    H = ns * storey
    nr = max(16, n // 4) if ground and kind != "kirik" else n
    yy, xx = np.mgrid[0:nr, 0:n]
    x = (xx + 0.5) / n * W
    z = (nr - 1 - yy + 0.5) / nr * H
    bi = (x // bay).astype(int)
    bx = np.mod(x, bay) - bay / 2
    sz = np.mod(z, storey)
    big = _noise(n, n / 12, rng)[:nr]
    fine = rng.random((nr, n))
    base = np.array(color)[None, None, :] * (0.94 + 0.08 * big[..., None] + 0.03 * (fine[..., None] - 0.5))
    h = 0.5 + 0.1 * big
    rgb = base.copy()

    if kind == "puit":  # horisontaalne laudis 18 cm, varjujoon iga laua all
        board = np.mod(z, 0.18)
        shade = np.where(board < 0.025, 0.72, 1.0 - 0.06 * (board / 0.18))
        rgb = rgb * shade[..., None]
        h = np.where(board < 0.025, 0.3, 0.55 + 0.2 * board / 0.18)
        corner = np.abs(np.mod(x + 0.1, W) - 0.1) < 0.09
        rgb = np.where(corner[..., None], np.array([0.93, 0.92, 0.88]), rgb)
    elif kind == "paneel":  # paneelide vuugid
        joint = (np.abs(bx) > bay / 2 - 0.03) | (sz < 0.03)
        rgb = np.where(joint[..., None], rgb * 0.62, rgb)
        h = np.where(joint, 0.2, h)
    elif kind == "krohv":  # vahekarniis iga korruse kohal
        band = (sz > storey - 0.18)
        rgb = np.where(band[..., None], rgb * 1.05, rgb)
        h = np.where(band, 0.7, h)

    if ground:
        dirt = np.clip(1 - z / 2.0, 0, 1)[..., None] * 0.12
        rgb = rgb * (1 - dirt)
        ph = 0.45 if kind == "puit" else 0.55
        plinth = z < ph
        stone = 0.42 + 0.08 * big + 0.05 * (fine - 0.5)
        rgb = np.where(plinth[..., None], np.stack([stone, stone * 0.98, stone * 0.95], -1), rgb)
        h = np.where(plinth, 0.75, h)

    # ilmastik: vihmajäljed (vertikaalsed triibud) ja laigulised krohviparandused
    streak = _noise(n, n / 60, rng)[0]  # üks rida -> veergude kaupa
    streak = np.clip((streak - 0.55) * 3, 0, 1)[None, :] * np.clip(1 - sz / storey, 0.3, 1)
    patch = np.clip((_noise(n, n / 10, rng)[:nr] - 0.62) * 4, 0, 1)
    rgb = rgb * (1 - 0.10 * streak[..., None]) * (1 - 0.06 * patch[..., None])
    if blank:
        return np.clip(rgb, 0, 1), _normal_from_height(h, 8.0)

    # aknad
    if kind == "kirik":
        ww, wh, sill = 1.4, 4.0, 1.8
        arc_c = sill + wh - ww / 2
        win = (np.abs(bx) < ww / 2) & (sz > sill) & ((sz < arc_c) | (np.hypot(bx, sz - arc_c) < ww / 2))
        frame = win & ((np.abs(bx) > ww / 2 - 0.1) | (sz < sill + 0.1) | (np.hypot(bx, sz - arc_c) > ww / 2 - 0.1) & (sz > arc_c)
                       | (np.abs(bx) < 0.04) | (np.abs(np.mod(sz - sill, 0.8)) < 0.04))
        frame_col = np.array([0.55, 0.5, 0.42])
    else:
        ww, wh, sill = {"krohv": (1.2, 1.55, 0.95), "puit": (1.0, 1.35, 0.85), "paneel": (1.5, 1.45, 0.85)}[kind]
        if ground and kind == "krohv":
            sill = 1.05
        win = (np.abs(bx) < ww / 2) & (sz > sill) & (sz < sill + wh)
        fw = 0.09 if kind == "puit" else 0.07
        frame = win & ((np.abs(bx) > ww / 2 - fw) | (sz < sill + fw) | (sz > sill + wh - fw)
                       | (np.abs(bx) < 0.035) | (np.abs(sz - (sill + wh * 0.68)) < 0.035))
        frame_col = np.array([0.92, 0.91, 0.88]) if kind != "paneel" else np.array([0.62, 0.6, 0.56])
    door = np.zeros_like(win)
    if ground and kind in ("krohv", "puit", "paneel"):
        dw, dh = (1.1, 2.3) if kind != "paneel" else (1.6, 2.2)
        door = (bi == 1) & (np.abs(bx) < dw / 2) & (z > (0.35 if kind == "puit" else 0.15)) & (z < dh)
        win = win & ~(bi == 1)
        frame = frame & ~(bi == 1)
    glass_t = np.clip((sz - sill) / wh, 0, 1)
    glass = np.stack([0.16 + 0.18 * glass_t, 0.20 + 0.2 * glass_t, 0.24 + 0.22 * glass_t], -1)
    glass *= (0.85 + 0.3 * _noise(n, n / 40, rng)[:nr])[..., None]
    # akna kaupa: osal kardin (hele, ülaosas), osal tume tuba, osal taeva peegeldus
    wid = bi * 7 + (z // storey).astype(int)
    look = rng.random(int(wid.max()) + 1)[wid]
    curtain = (look < 0.35) & (glass_t > 0.55 - 0.3 * look)
    cur_col = np.array([0.80, 0.77, 0.70]) * (0.85 + 0.3 * rng.random(int(wid.max()) + 1)[wid])[..., None]
    glass = np.where(curtain[..., None], cur_col * 0.75, glass)
    glass = np.where(((look > 0.8) & ~curtain)[..., None], glass * 0.55, glass)
    glass = np.where(((look > 0.6) & (look <= 0.8))[..., None], glass * 1.25 + 0.05, glass)
    rgb = np.where((win & ~frame)[..., None], glass, rgb)
    rgb = np.where(frame[..., None], frame_col, rgb)
    h = np.where(win & ~frame, 0.0, h)
    h = np.where(frame, 0.35, h)
    if kind == "puit":  # aknapiirdelauad
        trim = (np.abs(bx) < ww / 2 + 0.12) & (sz > sill - 0.12) & (sz < sill + wh + 0.18) & ~win
        rgb = np.where(trim[..., None], np.array([0.93, 0.92, 0.88]), rgb)
        h = np.where(trim, 0.7, h)
    else:
        ledge = (np.abs(bx) < ww / 2 + 0.08) & (sz > sill - 0.06) & (sz <= sill)
        rgb = np.where(ledge[..., None], rgb * 0.8, rgb)
        h = np.where(ledge, 0.8, h)
    if door.any():
        wood = 0.22 + 0.06 * big
        rgb = np.where(door[..., None], np.stack([wood * 1.2, wood * 0.85, wood * 0.6], -1), rgb)
        h = np.where(door, 0.25, h)
    return np.clip(rgb, 0, 1), _normal_from_height(h, 8.0)


def facade_materials(tex_dir: Path, res: int) -> dict:
    """{(tüüp, värvi nr): (esimene korrus, ülemised korrused, esimene aknata, ülemised aknata)}."""
    rng = np.random.default_rng(1227)
    out = {}
    for kind, T in TYPES.items():
        for ci, col in enumerate(T["colors"]):
            mats = []
            for blank in (False, True):
                for ground in (True, False):
                    if kind == "kirik" and (ground or blank):
                        continue
                    name = f"fassaad_{kind}_{ci}_{'all' if ground else 'yla'}{'_pime' if blank else ''}"
                    r = max(64, res // 2) if blank else res  # aknata sein: vähem detaili
                    rgb, nrm = facade_texture(kind, col, ground, r, rng, blank=blank)
                    dif = save_png(f"{name}_diffuse", rgb, tex_dir)
                    nor = save_png(f"{name}_normal", nrm, tex_dir, non_color=True)
                    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
                    textured_material(m, dif, nor, 0.85)
                    mats.append(m)
            if kind == "kirik":
                mats = mats * 4
            out[(kind, ci)] = tuple(mats[:4])
    return out


def windowed(center: Vector, normal: Vector, width: float, seed: int, road) -> bool:
    """Kas seinal on aknad: raja poole vaatav sein alati; muu sein 40 % tõenäosusega, kitsas (< 4 m) mitte."""
    if road is not None:
        near, *_ = road.find_nearest(center, 30.0)
        if near is not None:
            d = near - center
            d.z = 0
            if d.length < 1e-3 or normal.dot(d.normalized()) > 0.3:
                return True
    if width < 4.0:
        return False
    return (seed % 100) < 40


def classify(o, names: list[str], old_idx: np.ndarray) -> tuple[str, float, float]:
    """(tüüp, zmin, kõrgus) hoone seinte ja katuse kuju järgi."""
    me = o.data
    mw = o.matrix_world
    co = np.array([(mw @ v.co)[:] for v in me.vertices])
    zmin, zmax = float(co[:, 2].min()), float(co[:, 2].max())
    h = zmax - zmin
    xy = co[:, :2] - co[:, :2].mean(0)
    if len(xy) >= 3:
        ev, vec = np.linalg.eigh(np.cov(xy.T))
        proj = xy @ vec
        ext = proj.max(0) - proj.min(0)
        minor, major = float(ext.min()), float(ext.max())
    else:
        minor = major = 0.0
    roof_a = flat_a = 0.0
    for p in me.polygons:
        mi = int(old_idx[p.index])
        if mi < len(names) and names[mi].startswith(ROOF_MAT):
            nz = abs((mw.to_3x3() @ p.normal).normalized().z)
            roof_a += p.area
            flat_a += p.area if nz > 0.97 else 0.0
    flat = roof_a > 0 and flat_a / roof_a > 0.8
    r = zlib.crc32(o.name.encode()) % 100
    if h >= 20 and not flat and (h / max(minor, 1.0) > 1.6 or major < 30):
        return "kirik", zmin, h
    if h >= 12.0 and flat:
        return "paneel", zmin, h
    if h <= 9.0 and minor <= 13 and not flat and r < 65:
        return "puit", zmin, h
    return "krohv", zmin, h


# --- katused ----------------------------------------------------------------------
ROOF_TILE_M = 4.0  # katusetekstuuri üks kordus (m)
# katusetüüp: värvid (sRGB). Kivi- ja plekk-katus kõige levinumad, eterniit vanematel majadel.
ROOFS = {
    "kivi": [(0.60, 0.27, 0.18), (0.50, 0.24, 0.17), (0.66, 0.36, 0.24)],
    "plekk": [(0.30, 0.31, 0.32), (0.24, 0.37, 0.30), (0.44, 0.19, 0.15), (0.16, 0.16, 0.17)],
    "eterniit": [(0.58, 0.58, 0.55), (0.50, 0.50, 0.48)],
    "bituumen": [(0.24, 0.24, 0.25)],
}


def roof_texture(kind: str, color, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Katusetekstuur (n x n = ROOF_TILE_M x ROOF_TILE_M). u = piki räästast, v = mööda kallet üles."""
    px = n / ROOF_TILE_M  # pikslit meetris
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    dirt = _noise(n, n / 40, rng)
    fine = _noise(n, 1.5, rng)
    col = np.array(color, dtype=float)
    if kind == "kivi":  # kivikatus: read 0,33 m, kivid 0,25 m nihkega, iga rea alumine serv varjus
        rh, tw = 0.33 * px, 0.25 * px
        row = np.floor(yy / rh)
        fy = (yy % rh) / rh
        col_i = np.floor((xx + (row % 2) * tw / 2) / tw)
        fx = ((xx + (row % 2) * tw / 2) % tw) / tw
        tile_rng = np.random.default_rng(int(rng.integers(1 << 30)))
        jit = tile_rng.uniform(0.82, 1.12, size=(int(row.max()) + 2, int(col_i.max()) + 2))[row.astype(int), col_i.astype(int)]
        height = np.sin(np.pi * fx) * 0.5 + fy * 0.6  # kumer kivi, rea alaserv kõrgem (kattub)
        shade = 0.62 + 0.38 * np.clip(fy * 1.6, 0, 1)  # ülemise rea vari
        shade *= 0.85 + 0.15 * np.sin(np.pi * fx)
        g = jit * shade * (0.9 + 0.1 * fine)
    elif kind == "plekk":  # valtsplekk: püstvaltsid iga 0,5 m mööda kallet
        sw = 0.5 * px
        fx = (xx % sw) / sw
        seam = np.exp(-((fx - 0.03) / 0.03) ** 2) + np.exp(-((fx - 1.03) / 0.03) ** 2)
        height = seam
        g = (0.9 + 0.3 * seam - 0.28 * np.exp(-((fx - 0.1) / 0.05) ** 2)) * (0.95 + 0.05 * fine)  # valts + vari
        g *= 0.93 + 0.1 * _noise(n, n / 8, rng)[:, :1].repeat(n, 1).T  # kerge laineline peegeldus
    elif kind == "eterniit":  # laineline eterniit, laine 0,18 m
        wl = 0.18 * px
        wave = np.sin(2 * np.pi * xx / wl)
        height = wave * 0.5 + 0.5
        g = (0.84 + 0.16 * wave) * (0.9 + 0.1 * fine)
        rows = (yy % (1.2 * px)) < 2  # plaatide ülekate iga 1,2 m
        g = np.where(rows, g * 0.75, g)
        lichen = np.clip((_noise(n, 6, rng) - 0.72) * 5, 0, 1)  # samblikulaigud
        g = g * (1 - 0.25 * lichen)
    else:  # bituumen: rullid 1 m, liiv
        height = fine
        g = 0.85 + 0.2 * fine
        g = np.where((xx % px) < 2, g * 0.8, g)
    g = g * (0.82 + 0.3 * dirt)  # määrdumine ja pleekimine
    rgb = np.clip(col[None, None, :] * g[..., None], 0, 1)
    if kind in ("kivi", "eterniit"):  # sammal räästa pool
        moss = np.clip((_noise(n, 10, rng) - 0.7) * 4, 0, 1)[..., None] * 0.35
        rgb = rgb * (1 - moss) + np.array([0.32, 0.36, 0.2]) * moss
    return rgb, _normal_from_height(height, 3.0 if kind != "bituumen" else 1.0)


def roof_materials(tex_dir: Path, res: int) -> dict[str, list[bpy.types.Material]]:
    """{katusetüüp: [materjal iga värvi kohta]} -> katus_<tüüp>_<nr>."""
    rng = np.random.default_rng(4242)
    out: dict[str, list] = {}
    n = max(64, res // 2)
    for kind, colors in ROOFS.items():
        out[kind] = []
        for ci, col in enumerate(colors):
            name = f"katus_{kind}_{ci}"
            rgb, nrm = roof_texture(kind, col, n, rng)
            dif = save_png(f"{name}_diffuse", rgb, tex_dir)
            nor = save_png(f"{name}_normal", nrm, tex_dir, non_color=True)
            m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
            textured_material(m, dif, nor, 0.45 if kind == "plekk" else 0.85)
            out[kind].append(m)
    return out


def pick_roof(kind: str, flat: bool, crc: int) -> tuple[str, int]:
    """Katusetüüp hoone tüübi ja kuju järgi; juhuslik, aga sama hoone saab alati sama katuse."""
    r = (crc >> 8) % 100
    if flat:
        t = "bituumen"
    elif kind == "kirik":
        t = "plekk"
    elif kind == "puit":
        t = "plekk" if r < 45 else ("eterniit" if r < 75 else "kivi")
    else:
        t = "kivi" if r < 50 else ("plekk" if r < 85 else "eterniit")
    return t, (crc >> 16) % len(ROOFS[t])


def dress_buildings(tex_dir: Path, res: int) -> dict:
    """Iga LOD2 hoone: tüüp -> esimene korrus + ülemised korrused (lõige korruse kõrgusel), katus ortolt."""
    buildings = [o for o in mesh_objects("MaRu") if not o.hide_render and any(
        s.material and s.material.name.startswith(WALL_MAT) for s in o.material_slots)]
    if not buildings:
        return {}
    facades = facade_materials(tex_dir, res)
    road = _bvh(mesh_objects("Rada"))
    roofs = roof_materials(tex_dir, res)
    counts: dict[str, int] = {}
    roof_counts: dict[str, int] = {}
    for o in buildings:
        me = o.data
        mw = o.matrix_world
        names = [s.material.name.split(".")[0] if s.material else "" for s in o.material_slots]
        old_idx = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("material_index", old_idx)
        kind, zmin, h = classify(o, names, old_idx)
        counts[kind] = counts.get(kind, 0) + 1
        T = TYPES[kind]
        crc = zlib.crc32(o.name.encode())
        g_mat, u_mat, gb_mat, ub_mat = facades[(kind, crc % len(T["colors"]))]
        rnz = [abs((mw.to_3x3() @ p.normal).normalized().z) for p in me.polygons
               if (mw.to_3x3() @ p.normal).normalized().z > 0.3]
        rtype, rci = pick_roof(kind, bool(rnz) and float(np.mean(np.array(rnz) > 0.97)) > 0.8, crc)
        roof = roofs[rtype][rci]
        roof_counts[rtype] = roof_counts.get(rtype, 0) + 1
        W = T["bays"] * T["bay"]
        storey = T["storey"]
        Hu = storey * (2 if kind == "kirik" else UPPER_STOREYS)
        u_off = (crc // 7 % T["bays"]) / T["bays"]
        split = kind != "kirik" and h > storey * 1.3
        cut = zmin + storey

        bm = bmesh.new()
        bm.from_mesh(me)
        if split:
            inv = mw.inverted()
            no = (mw.to_3x3().transposed() @ Vector((0, 0, 1))).normalized()
            geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
            bmesh.ops.bisect_plane(bm, geom=geom, plane_co=inv @ Vector((0, 0, cut)), plane_no=no)
        uvl = bm.loops.layers.uv.verify()
        m3 = mw.to_3x3()
        # aknad/pime sein: otsus seina (normaali suuna) kaupa, mõlemal korrusel sama
        wall_win: dict[tuple, bool] = {}
        for f in bm.faces:
            mi = f.material_index
            if (names[mi] if mi < len(names) else WALL_MAT).startswith(ROOF_MAT):
                continue
            nrm = (m3 @ f.normal).normalized()
            if abs(nrm.z) > 0.7:
                continue
            key = (round(math.degrees(math.atan2(nrm.y, nrm.x)) / 5),)
            pts = [mw @ lp.vert.co for lp in f.loops]
            c = sum(pts, Vector()) / len(pts)
            xs = [p.x * -nrm.y + p.y * nrm.x for p in pts]
            prev = wall_win.get(key)
            w = max(xs) - min(xs)
            if prev is None or (not prev and windowed(c, nrm, w, crc + key[0] * 31, road)):
                wall_win[key] = windowed(c, nrm, w, zlib.crc32(f"{o.name}{key}".encode()), road)
        for f in bm.faces:
            mi = f.material_index
            kind_f = names[mi] if mi < len(names) else WALL_MAT
            pts = [mw @ lp.vert.co for lp in f.loops]
            nw = (m3 @ f.normal).normalized()
            # katus: LOD2_Katus või iga ülespoole vaatav kaldpind (ka märgistamata)
            if kind_f.startswith(ROOF_MAT) or nw.z > 0.3:
                f.material_index = 2
                r_dir = Vector((-nw.y, nw.x, 0.0))  # piki räästast
                r_dir = r_dir.normalized() if r_dir.length > 1e-3 else Vector((1, 0, 0))
                up = nw.cross(r_dir).normalized()  # mööda kallet üles
                for lp, w in zip(f.loops, pts):
                    lp[uvl].uv = (w.dot(r_dir) / ROOF_TILE_M, w.dot(up) / ROOF_TILE_M)
                continue
            zc = sum(p.z for p in pts) / len(pts)
            upper = split and zc > cut
            f.material_index = 1 if upper or (kind == "kirik") else 0
            nrm = m3 @ f.normal
            nn = nrm.normalized()
            if abs(nn.z) <= 0.7 and kind != "kirik":
                key = (round(math.degrees(math.atan2(nn.y, nn.x)) / 5),)
                if not wall_win.get(key, True):
                    f.material_index += 3  # 3 = esimene korrus aknata, 4 = ülemised aknata
            t = Vector((-nrm.y, nrm.x, 0.0))
            t = t.normalized() if t.length > 1e-6 else Vector((1, 0, 0))
            for lp, w in zip(f.loops, pts):
                u = (w.x * t.x + w.y * t.y) / W + u_off
                v = (w.z - cut) / Hu if upper else ((w.z - zmin) / (Hu if kind == "kirik" else storey))
                lp[uvl].uv = (u, v)
        new_idx = np.array([f.material_index for f in bm.faces], dtype=np.int32)
        bm.to_mesh(me)
        bm.free()
        me.materials.clear()  # nullib material_index'id, seepärast taastatakse need allpool
        for m in (g_mat, u_mat, roof, gb_mat, ub_mat):
            me.materials.append(m)
        me.polygons.foreach_set("material_index", new_idx)
        me.update()
    counts["_katused"] = roof_counts
    return counts


# --- puud ------------------------------------------------------------------------
def _icosphere(subdiv: bool = True):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
         (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(p) / np.linalg.norm(p) for p in v]
    if not subdiv:
        return np.array(v), np.array(f)
    cache = {}

    def mid(a, b):
        k = (min(a, b), max(a, b))
        if k not in cache:
            m = v[a] + v[b]
            v.append(m / np.linalg.norm(m))
            cache[k] = len(v) - 1
        return cache[k]

    f2 = []
    for a, b, c in f:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        f2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.array(v), np.array(f2)


def tree_materials(tex_dir: Path) -> tuple[bpy.types.Material, bpy.types.Material]:
    rng = np.random.default_rng(77)
    n = 256
    leaf = _noise(n, 3, rng)
    fine = _noise(n, 1, rng)
    clump = _noise(n, 18, rng)
    # lehekobarad: heledad tipud, tumedad vahed (sügavus), alumine pool varjus (UV v = võra kõrgus)
    gaps = _noise(n, 6, rng)
    holes = np.clip((gaps - 0.5) * 3.5, 0, 1)  # tumedad lõhed lehekobarate vahel
    g = (0.2 + 0.18 * leaf + 0.14 * clump + 0.1 * fine) * (1 - 0.6 * holes)
    shade = np.linspace(1.08, 0.5, n)[:, None]  # rida 0 = võra ülaosa
    g = g * shade
    rgb = np.stack([g * 0.6, g * 0.86, g * 0.38], -1)
    dif = save_png("puu_vora_diffuse", rgb, tex_dir)
    nor = save_png("puu_vora_normal", _normal_from_height(leaf + clump - holes, 4.0), tex_dir, non_color=True)
    crown = bpy.data.materials.get("puu_vora") or bpy.data.materials.new("puu_vora")
    textured_material(crown, dif, nor, 0.9)
    bark = _noise(n, 2, rng)
    b = 0.25 + 0.12 * bark
    dif = save_png("puu_tyvi_diffuse", np.stack([b * 1.0, b * 0.9, b * 0.8], -1), tex_dir)
    nor = save_png("puu_tyvi_normal", _normal_from_height(bark, 3.0), tex_dir, non_color=True)
    trunk = bpy.data.materials.get("puu_tyvi") or bpy.data.materials.new("puu_tyvi")
    textured_material(trunk, dif, nor, 0.95)
    return trunk, crown


def _bvh(objs) -> BVHTree | None:
    verts, polys = [], []
    for o in objs:
        mw = o.matrix_world
        base = len(verts)
        verts += [mw @ v.co for v in o.data.vertices]
        polys += [[base + i for i in p.vertices] for p in o.data.polygons]
    return BVHTree.FromPolygons(verts, polys) if polys else None


def build_trees(csv_path: Path, tex_dir: Path, road_clear_m: float = 1.0) -> int:
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(tuple(float(r[k]) for k in ("x", "y", "z", "h", "r")))
    if not rows:
        return 0
    road = _bvh(mesh_objects("Rada"))
    bldg = _bvh([o for o in mesh_objects("MaRu") if not o.hide_render and "DTM" not in o.name.upper()
                 and "MAASTIK" not in o.name.upper() and len(o.data.polygons) > 0])
    up, down = Vector((0, 0, 1)), Vector((0, 0, -1))
    keep = []
    for x, y, z, h, r in rows:
        base = Vector((x, y, z))
        if road:
            hit = road.ray_cast(base + up * 20, down, 40)
            near, *_ = road.find_nearest(base, road_clear_m + 6)
            if hit[0] is not None or (near is not None and math.hypot(near.x - x, near.y - y) < road_clear_m):
                continue
        if bldg:
            hit = bldg.ray_cast(base + up * 0.3, up, 60)
            if hit[0] is not None:
                continue
        keep.append((x, y, z, h, r))
    if not keep:
        return 0

    sv, sf = _icosphere()
    sv0, sf0 = _icosphere(subdiv=False)  # väikesed kõrvalkobarad: 20 kolmnurka (polüarv ~1800 puu juures)
    rng = np.random.default_rng(5)
    seg = 6
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V, F, M, UV = [], [], [], []
    off = 0
    for x, y, z, h, r in keep:
        # tüvi: kuusnurkne prisma maapinnast võrani
        tr = 0.08 + 0.012 * h
        top = 0.45 * h
        ring0 = np.column_stack([x + tr * np.cos(ang), y + tr * np.sin(ang), np.full(seg, z - 0.3)])
        ring1 = np.column_stack([x + tr * 0.7 * np.cos(ang), y + tr * 0.7 * np.sin(ang), np.full(seg, z + top)])
        V.append(np.vstack([ring0, ring1]))
        for i in range(seg):
            j = (i + 1) % seg
            F.append([off + i, off + j, off + seg + j, off + seg + i])
            M.append(0)
            UV.append([(i / seg, 0), ((i + 1) / seg, 0), ((i + 1) / seg, top / 2), (i / seg, top / 2)])
        off += 2 * seg
        # võra: põhikobar + 2-4 väiksemat kobarat ümber selle (lehtpuu ebaühtlane siluett)
        cz = z + 0.35 * h + 0.65 * h / 2
        rz = 0.65 * h / 2
        clumps = [(np.zeros(3), np.array([r, r * (0.85 + 0.3 * rng.random()), rz]) * 0.82)]
        for _ in range(int(rng.integers(2, 5)) if r > 1.2 else 0):
            az = rng.random() * 2 * np.pi
            el = 0.15 + 0.85 * rng.random()  # pigem ülemises pooles
            d = np.array([np.cos(az) * r * 0.55, np.sin(az) * r * 0.55, (el - 0.35) * rz * 0.9])
            clumps.append((d, np.array([r, r, rz]) * (0.42 + 0.2 * rng.random())))
        for ci, (d, scale) in enumerate(clumps):
            cv, cf = (sv, sf) if ci == 0 else (sv0, sf0)
            jitter = 1 + 0.22 * (rng.random(len(cv)) - 0.5)
            pts = cv * jitter[:, None] * scale + np.array([x, y, cz]) + d
            V.append(pts)
            for a, b, c in cf:
                F.append([off + a, off + b, off + c])
                M.append(1)
                uvs = []
                for k in (a, b, c):
                    px, py, pz = cv[k]
                    uvs.append((0.5 + math.atan2(py, px) / (2 * math.pi), 0.5 + pz * 0.5))
                UV.append(uvs)
            off += len(cv)
    V = np.vstack(V)
    col = get_collection("Puud")
    old = bpy.data.objects.get("puud")
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    me = bpy.data.meshes.new("puud")
    me.from_pydata(V.tolist(), [], F)
    trunk, crown = tree_materials(tex_dir)
    me.materials.append(trunk)
    me.materials.append(crown)
    me.polygons.foreach_set("material_index", np.array(M, dtype=np.int32))
    uvl = me.uv_layers.new(name="UVMap")
    flat = [uv for face in UV for uv in face]
    uvl.data.foreach_set("uv", np.array(flat, dtype=np.float32).ravel())
    for p in me.polygons:
        p.use_smooth = p.material_index == 1
    me.update()
    ob = bpy.data.objects.new("puud", me)
    col.objects.link(ob)
    return len(keep)


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="dress_city.py")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--textures", required=True, type=Path)
    ap.add_argument("--save", required=True, type=Path)
    ap.add_argument("--tex-res", type=int, default=1024)
    a = ap.parse_args(argv)

    counts = dress_buildings(a.textures, a.tex_res)
    rc = counts.pop("_katused", {})
    log(f"hooned: {sum(counts.values())} (" + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        + "; katused: " + ", ".join(f"{k} {v}" for k, v in sorted(rc.items())) + "; esimene korrus eraldi)")
    trees_csv = a.out / "trees_local.csv"
    if trees_csv.exists():
        log(f"puud: {build_trees(trees_csv, a.textures)}")
    else:
        log("trees_local.csv puudub, puid ei lisa")
    save(a.save)


if __name__ == "__main__":
    main(script_args())
