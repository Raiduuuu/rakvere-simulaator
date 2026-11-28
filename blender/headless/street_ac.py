"""Teemärgistus ja tänavainventar: keskjoon, ülekäigurajad, start-finiš, valgustid, märgid, pingid.

    blender -b rakvere.blend -P blender/headless/street_ac.py -- --out <torustiku out> \
        --textures <kaust> --save rakvere.blend [--start-s 0]

Sisend: out/teelint_keskjoon.csv (kohustuslik), out/osm_objektid_local.json (valikuline,
``python -m rakvere osm-objects``). OSM-i puudumisel paigutatakse valgustid iga 30 m järel
paremale kõnniteele ja märgistuseks jääb keskjoon + start-finiš.

* Kollektsioon "Margid": valge teevärv 1,2 cm teest kõrgemal (ainult visuaal, AC füüsikat ei mõjuta).
  - katkendlik keskjoon (3 m joon / 9 m vahe) asfaldil, kus laius >= 5,5 m;
  - sebra (0,5 m triibud) OSM-i ülekäiguradadel, mis ristuvad trassiga (ainult asfalt);
  - kabemustriga start-finišjoon kohal --start-s.
* Kollektsioon "Inventar": tänavavalgustid (vanalinnas laternad), liiklusmärgid (OSM
  traffic_sign / stop / give_way / maxspeed, ülekäiguraja märgid), foorid, pingid,
  prügikastid, aiad / müürid / hekid OSM-ist. Märgid on päris kujuga (kolmnurk, kaheksanurk,
  ring, ruut), nii et läbipaistvust pole vaja.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

from _common import get_collection, log, mesh_objects, save, script_args  # noqa: E402
from track_ac import _noise, _normal_from_height, save_png, textured_material  # noqa: E402

UP = Vector((0, 0, 1))
PAINT_LIFT = 0.012
KERB_W, WALK_W = 0.3, 2.0


# --- keskjoon ------------------------------------------------------------------------
class Centerline:
    def __init__(self, path: Path):
        s, x, y, z, w, surf, street = [], [], [], [], [], [], []
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                s.append(float(r["s_m"]))
                x.append(float(r["x"]))
                y.append(float(r["y"]))
                z.append(float(r["z"]))
                w.append(float(r["width_m"]))
                surf.append(r.get("surface", "ASPHALT"))
                street.append(r.get("street", ""))
        self.s, self.x, self.y, self.z, self.w = map(np.array, (s, x, y, z, w))
        self.surf, self.street = surf, street
        self.ds = float(self.s[1] - self.s[0])
        self.total = float(self.s[-1] + self.ds)
        dx = np.roll(self.x, -1) - np.roll(self.x, 1)
        dy = np.roll(self.y, -1) - np.roll(self.y, 1)
        L = np.hypot(dx, dy)
        L[L == 0] = 1
        self.tx, self.ty = dx / L, dy / L

    def idx(self, s: float) -> int:
        return int(round((s % self.total) / self.ds)) % len(self.s)

    def frame(self, s: float):
        """(punkt, suund, parem, laius, kate) kaugusel s."""
        i = self.idx(s)
        d = Vector((self.tx[i], self.ty[i], 0.0))
        return Vector((self.x[i], self.y[i], self.z[i])), d, Vector((d.y, -d.x, 0.0)), float(self.w[i]), self.surf[i]

    def nearest(self, x: float, y: float) -> tuple[int, float, float]:
        """(indeks, kaugus, külg): külg > 0 = sõidusuunas paremal."""
        dx, dy = x - self.x, y - self.y
        d2 = dx * dx + dy * dy
        i = int(np.argmin(d2))
        side = dx[i] * self.ty[i] - dy[i] * self.tx[i]
        return i, float(math.sqrt(d2[i])), float(side)


# --- mesh-ehitaja ----------------------------------------------------------------------
class MeshBuilder:
    def __init__(self):
        self.V, self.F, self.M, self.UV = [], [], [], []
        self.mats: list[str] = []

    def mat(self, name: str) -> int:
        if name not in self.mats:
            self.mats.append(name)
        return self.mats.index(name)

    def face(self, pts, mat: str, uvs=None):
        base = len(self.V)
        self.V += [tuple(p) for p in pts]
        self.F.append(list(range(base, base + len(pts))))
        self.M.append(self.mat(mat))
        self.UV.append(uvs or [(0.0, 0.0)] * len(pts))

    def box(self, c: Vector, size, mat: str, fwd: Vector | None = None):
        """Telgjoondatud (fwd ümber z pööratud) risttahukas keskpunktiga c."""
        f = (fwd or Vector((0, 1, 0))).normalized()
        r = Vector((f.y, -f.x, 0))
        sx, sy, sz = size[0] / 2, size[1] / 2, size[2] / 2
        P = [c + r * a * sx + f * b * sy + UP * h * sz
             for h in (-1, 1) for b in (-1, 1) for a in (-1, 1)]
        quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        for q in quads:
            self.face([P[i] for i in q], mat, [(0, 0), (1, 0), (1, 1), (0, 1)])

    def cyl(self, base: Vector, r0: float, h: float, mat: str, seg: int = 8, r1: float | None = None,
            caps: bool = True):
        r1 = r0 if r1 is None else r1
        a = [2 * math.pi * k / seg for k in range(seg)]
        lo = [base + Vector((r0 * math.cos(t), r0 * math.sin(t), 0)) for t in a]
        hi = [base + Vector((r1 * math.cos(t), r1 * math.sin(t), h)) for t in a]
        for k in range(seg):
            j = (k + 1) % seg
            self.face([lo[k], lo[j], hi[j], hi[k]], mat,
                      [(k / seg, 0), ((k + 1) / seg, 0), ((k + 1) / seg, h), (k / seg, h)])
        if caps:
            self.face(hi, mat)
            self.face(lo[::-1], mat)

    def tube(self, a: Vector, b: Vector, r: float, mat: str, seg: int = 6):
        """Silinder punktist a punkti b (nt latern, valgusti käpp)."""
        ax = (b - a)
        L = ax.length
        if L < 1e-6:
            return
        ax.normalize()
        u = ax.cross(UP if abs(ax.z) < 0.9 else Vector((1, 0, 0))).normalized()
        v = ax.cross(u)
        ring = [(math.cos(2 * math.pi * k / seg), math.sin(2 * math.pi * k / seg)) for k in range(seg)]
        lo = [a + (u * c + v * s) * r for c, s in ring]
        hi = [b + (u * c + v * s) * r for c, s in ring]
        for k in range(seg):
            j = (k + 1) % seg
            self.face([lo[k], lo[j], hi[j], hi[k]], mat)

    def plate(self, c: Vector, nf: Vector, shape2d, cell, mat_front: str, mat_back: str):
        """Lame märk: kuju [(px, py)] m, esikülg normaaliga nf, UV atlase lahtrisse cell=(u0, v0, du, dv)."""
        nf = Vector((nf.x, nf.y, 0)).normalized()
        a = (-nf).cross(UP).normalized()  # vaataja parem
        ext = max(max(abs(px), abs(py)) for px, py in shape2d) * 2
        pts = [c + a * px + UP * py for px, py in shape2d]
        u0, v0, du, dv = cell
        uvs = [(u0 + (px / ext + 0.5) * du, v0 + (py / ext + 0.5) * dv) for px, py in shape2d]
        self.face(pts, mat_front, uvs)
        back = [p - nf * 0.01 for p in pts[::-1]]
        self.face(back, mat_back)

    def to_object(self, name: str, col, materials: dict) -> bpy.types.Object | None:
        if not self.F:
            return None
        old = bpy.data.objects.get(name)
        if old:
            bpy.data.objects.remove(old, do_unlink=True)
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.V, [], self.F)
        for m in self.mats:
            me.materials.append(materials[m])
        me.polygons.foreach_set("material_index", np.array(self.M, dtype=np.int32))
        uvl = me.uv_layers.new(name="UVMap")
        flat = [uv for face in self.UV for uv in face]
        uvl.data.foreach_set("uv", np.array(flat, dtype=np.float32).ravel())
        me.validate()
        me.update()
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        return ob


def shape(kind: str, size: float):
    h = size / 2
    if kind == "tri_down":
        return [(-h, h * 0.75), (0, -h * 0.98), (h, h * 0.75)][::-1]
    if kind == "oct":
        return [(h * math.cos(math.pi / 8 + k * math.pi / 4), h * math.sin(math.pi / 8 + k * math.pi / 4))
                for k in range(8)]
    if kind == "circle":
        return [(h * math.cos(2 * math.pi * k / 20), h * math.sin(2 * math.pi * k / 20)) for k in range(20)]
    if kind == "diamond":
        return [(0, -h), (h, 0), (0, h), (-h, 0)]
    return [(-h, -h), (h, -h), (h, h), (-h, h)]


# --- märkide atlas (4 x 2 lahtrit) -----------------------------------------------------
FONT = {  # 5 x 7 bitmap
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
}
SIGN_CELLS = ["give_way", "stop", "crossing", "speed50", "speed30", "no_entry", "priority", "generic"]
SIGN_SHAPE = {"give_way": "tri_down", "stop": "oct", "crossing": "square", "speed50": "circle", "speed30": "circle",
              "no_entry": "circle", "priority": "diamond", "generic": "square"}
RED, WHITE, BLUE, BLACK, YELLOW = (0.78, 0.07, 0.07), (0.95, 0.95, 0.93), (0.05, 0.3, 0.65), (0.05, 0.05, 0.05), (0.98, 0.78, 0.1)


def _text(img, txt: str, cx: float, cy: float, h: float, col):
    n = img.shape[0]
    px = h / 7
    W = len(txt) * 6 * px - px
    x0 = cx - W / 2
    for k, ch in enumerate(txt):
        for r, row in enumerate(FONT[ch]):
            for c, bit in enumerate(row):
                if bit == "1":
                    xa = int(x0 + (k * 6 + c) * px)
                    ya = int(cy - h / 2 + r * px)
                    img[max(ya, 0):min(int(ya + px + 1), n), max(xa, 0):min(int(xa + px + 1), n)] = col


def sign_atlas(cell: int = 256) -> np.ndarray:
    img = np.ones((cell * 2, cell * 4, 3)) * 0.6
    yy, xx = np.mgrid[0:cell, 0:cell]
    u = (xx + 0.5) / cell * 2 - 1     # -1..1, paremale
    v = 1 - (yy + 0.5) / cell * 2     # -1..1, üles
    r = np.hypot(u, v)
    for k, name in enumerate(SIGN_CELLS):
        c = np.ones((cell, cell, 3)) * np.array(WHITE)
        if name == "give_way":  # ümberpööratud kolmnurk, punane ääris
            d = np.maximum.reduce([v - 0.75, -0.866 * u - 0.5 * v - 0.49 + 0.0, 0.866 * u - 0.5 * v - 0.49])
            c[d > -0.22] = RED
        elif name == "stop":
            c[:] = RED
            oct_d = np.maximum(np.abs(u), np.abs(v)) * 0.0 + np.maximum.reduce(
                [np.abs(u), np.abs(v), (np.abs(u) + np.abs(v)) / math.sqrt(2)])
            c[(oct_d > 0.86) & (oct_d < 0.93)] = WHITE
            _text(c, "STOP", cell / 2, cell / 2, cell * 0.24, WHITE)
        elif name == "crossing":
            c[:] = BLUE
            tri = np.maximum.reduce([-v - 0.62, 0.866 * u + 0.5 * v - 0.45, -0.866 * u + 0.5 * v - 0.45])
            c[tri < 0] = WHITE
            fig = (np.hypot(u - 0.05, v - 0.28) < 0.09) | ((np.abs(u - 0.02) < 0.05) & (v > -0.25) & (v < 0.2))
            fig |= (np.abs((u - 0.02) + (v + 0.25) * 0.6) < 0.045) & (v < -0.25) & (v > -0.55)
            fig |= (np.abs((u - 0.02) - (v + 0.25) * 0.6) < 0.045) & (v < -0.25) & (v > -0.55)
            fig |= (np.abs(v - 0.05 - (u - 0.02) * 0.3) < 0.04) & (np.abs(u - 0.02) < 0.28)
            c[fig] = BLACK
            for k2 in range(-3, 4):
                c[(np.abs(u - k2 * 0.16) < 0.05) & (v < -0.58) & (v > -0.68)] = BLACK
        elif name in ("speed50", "speed30"):
            c[(r > 0.72) & (r < 1.0)] = RED
            _text(c, name[-2:], cell / 2, cell / 2, cell * 0.42, BLACK)
        elif name == "no_entry":
            c[r < 1.0] = RED
            c[(np.abs(v) < 0.16) & (np.abs(u) < 0.66)] = WHITE
        elif name == "priority":
            d = np.abs(u) + np.abs(v)
            c[d < 0.72] = YELLOW
            c[(d > 0.86) & (d < 0.92)] = BLACK
        else:
            c[(np.abs(u) > 0.9) | (np.abs(v) > 0.9)] = BLACK
            c[(np.abs(u) < 0.6) & (np.abs(v - 0.3) < 0.06)] = BLACK
            c[(np.abs(u) < 0.6) & (np.abs(v + 0.1) < 0.06)] = BLACK
        row, col = divmod(k, 4)
        img[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell] = c
    return img


def sign_cell(name: str) -> tuple[float, float, float, float]:
    k = SIGN_CELLS.index(name)
    row, col = divmod(k, 4)
    # pildi rida 0 = ülaserv; Blenderi v = 0 = alaserv
    return col / 4, 1 - (row + 1) / 2, 1 / 4, 1 / 2


def sign_kind(tags: dict, kind: str) -> str:
    v = str(tags.get("traffic_sign", "")).lower()
    if kind == "stop" or "stop" in v:
        return "stop"
    if kind == "give_way" or "give_way" in v:
        return "give_way"
    if "crossing" in v:
        return "crossing"
    ms = str(tags.get("maxspeed", ""))
    if "maxspeed" in v or ms:
        return "speed30" if ms.startswith("30") else "speed50"
    if "no_entry" in v:
        return "no_entry"
    if "priority" in v:
        return "priority"
    return "generic"


# --- materjalid -------------------------------------------------------------------------
def _flat(name: str, rgb, rough: float = 0.6, emit: float = 0.0, metal: float = 0.0) -> bpy.types.Material:
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*[c ** 2.2 for c in rgb], 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if emit > 0:
        key = "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"
        bsdf.inputs[key].default_value = (*[c ** 2.2 for c in rgb], 1)
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emit
    m.diffuse_color = (*[c ** 2.2 for c in rgb], 1)
    return m


def make_materials(tex_dir: Path) -> dict:
    rng = np.random.default_rng(611)
    mats = {
        "teevarv": _flat("teevarv", (0.93, 0.93, 0.9), 0.55),
        "metall_hall": _flat("metall_hall", (0.45, 0.47, 0.48), 0.45, metal=0.6),
        "metall_tume": _flat("metall_tume", (0.12, 0.13, 0.13), 0.5, metal=0.5),
        "lamp_klaas": _flat("lamp_klaas", (1.0, 0.92, 0.75), 0.2, emit=1.5),
        "silt_taga": _flat("silt_taga", (0.55, 0.56, 0.57), 0.5, metal=0.4),
        "foor_must": _flat("foor_must", (0.04, 0.04, 0.04), 0.6),
        "foor_punane": _flat("foor_punane", (0.9, 0.1, 0.05), 0.3, emit=2.0),
        "foor_kollane": _flat("foor_kollane", (0.25, 0.2, 0.05), 0.3),
        "foor_roheline": _flat("foor_roheline", (0.05, 0.2, 0.1), 0.3),
        "pink_puit": None,
        "aed_puit": None,
        "myyr_kivi": None,
        "hekk": None,
    }
    img = sign_atlas()
    dif = save_png("margid_atlas_diffuse", img, tex_dir)
    m = bpy.data.materials.get("margid") or bpy.data.materials.new("margid")
    flatn = np.zeros(img.shape) + np.array([0.5, 0.5, 1.0])
    textured_material(m, dif, save_png("margid_atlas_normal", flatn, tex_dir, non_color=True), 0.35)
    mats["margid"] = m
    n = 256
    grain = _noise(n, 2, rng)
    plank = (np.arange(n)[:, None] // 32 % 2) * 0.05
    wood = 0.32 + 0.12 * grain + plank
    for name, tint in (("pink_puit", (1.0, 0.72, 0.48)), ("aed_puit", (0.85, 0.75, 0.62))):
        rgb = np.stack([wood * tint[0], wood * tint[1], wood * tint[2]], -1) * 1.4
        d = save_png(f"{name}_diffuse", np.clip(rgb, 0, 1), tex_dir)
        nn = save_png(f"{name}_normal", _normal_from_height(grain + plank, 3.0), tex_dir, non_color=True)
        mm = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        textured_material(mm, d, nn, 0.85)
        mats[name] = mm
    stone = _noise(n, 6, rng)
    yy, xx = np.mgrid[0:n, 0:n]
    joints = ((yy % 32) < 2) | (((xx + (yy // 32 % 2) * 24) % 48) < 2)
    s = 0.55 + 0.2 * stone
    s = np.where(joints, 0.35, s)
    rgb = np.stack([s * 0.95, s * 0.92, s * 0.85], -1)
    d = save_png("myyr_kivi_diffuse", rgb, tex_dir)
    nn = save_png("myyr_kivi_normal", _normal_from_height(np.where(joints, 0.0, 0.5 + 0.3 * stone), 6.0), tex_dir,
                  non_color=True)
    mm = bpy.data.materials.get("myyr_kivi") or bpy.data.materials.new("myyr_kivi")
    textured_material(mm, d, nn, 0.9)
    mats["myyr_kivi"] = mm
    mats["hekk"] = bpy.data.materials.get("puu_vora") or _flat("hekk", (0.2, 0.33, 0.15), 0.9)
    return mats


# --- projektsioon ------------------------------------------------------------------------
def make_bvh(objs) -> BVHTree | None:
    verts, polys = [], []
    for o in objs:
        mw = o.matrix_world
        base = len(verts)
        verts += [mw @ v.co for v in o.data.vertices]
        polys += [[base + i for i in p.vertices] for p in o.data.polygons]
    return BVHTree.FromPolygons(verts, polys) if polys else None


class Ground:
    def __init__(self):
        self.road = make_bvh(mesh_objects("Rada"))
        terrain = [o for o in mesh_objects("MaRu") if "MAASTIK" in o.name.upper() or "DTM" in o.name.upper()]
        self.terrain = make_bvh(terrain)
        bl = [o for o in mesh_objects("MaRu") if not o.hide_render and o not in terrain and len(o.data.polygons)]
        self.bldg = make_bvh(bl)

    def road_z(self, x: float, y: float, z_hint: float) -> float | None:
        if self.road is None:
            return None
        hit = self.road.ray_cast(Vector((x, y, z_hint + 5)), Vector((0, 0, -1)), 15)
        return hit[0].z if hit[0] is not None else None

    def z(self, x: float, y: float, z_hint: float) -> float:
        best = None
        for b in (self.road, self.terrain):
            if b is None:
                continue
            hit = b.ray_cast(Vector((x, y, z_hint + 30)), Vector((0, 0, -1)), 80)
            if hit[0] is not None and (best is None or hit[0].z > best):
                best = hit[0].z
        return z_hint if best is None else best

    def in_building(self, p: Vector, clear: float = 0.6) -> bool:
        if self.bldg is None:
            return False
        if self.bldg.ray_cast(p + UP * 0.3, UP, 40)[0] is not None:
            return True
        near = self.bldg.find_nearest(p + UP * 1.0, clear)
        return near[0] is not None


# --- teemärgistus --------------------------------------------------------------------------
def _strip(mb: MeshBuilder, gr: Ground, pts_l, pts_r, z_hint):
    """Riba vasak/parem servapunktide järgi, z teelt."""
    L = [Vector((p.x, p.y, (gr.road_z(p.x, p.y, z_hint) or z_hint) + PAINT_LIFT)) for p in pts_l]
    R = [Vector((p.x, p.y, (gr.road_z(p.x, p.y, z_hint) or z_hint) + PAINT_LIFT)) for p in pts_r]
    for k in range(len(L) - 1):
        mb.face([L[k], R[k], R[k + 1], L[k + 1]], "teevarv")


def center_dashes(mb, gr, cl: Centerline, dash=3.0, gap=9.0, half=0.06, min_w=5.5) -> int:
    n = 0
    s = 0.0
    while s < cl.total - dash:
        i = cl.idx(s)
        if cl.surf[i] == "ASPHALT" and cl.w[i] >= min_w and cl.w[cl.idx(s + dash)] >= min_w:
            pl, pr = [], []
            for t in np.linspace(s, s + dash, 4):
                p, d, r, w, _ = cl.frame(t)
                pl.append(p - r * half)
                pr.append(p + r * half)
            _strip(mb, gr, pl, pr, float(cl.z[i]))
            n += 1
        s += dash + gap
    return n


def zebra(mb, gr, cl: Centerline, s0: float, length=3.0, stripe=0.5) -> None:
    p, d, r, w, _ = cl.frame(s0)
    k = max(1, int((w - 0.5 + stripe) / (2 * stripe)))  # triipe, 0,25 m vaba mõlemas servas
    lat = -(k * 2 * stripe - stripe) / 2
    for _ in range(k):
        pl = [p + r * lat + d * t for t in (-length / 2, 0, length / 2)]
        pr = [p + r * (lat + stripe) + d * t for t in (-length / 2, 0, length / 2)]
        _strip(mb, gr, pl, pr, p.z)
        lat += 2 * stripe


def start_line(mb, gr, cl: Centerline, s0: float, sq=0.5) -> None:
    p, d, r, w, _ = cl.frame(s0)
    n = int(w // sq)
    lat0 = -n * sq / 2
    for row in range(2):
        for k in range(n):
            if (k + row) % 2:
                continue
            a = lat0 + k * sq
            t0, t1 = row * sq, (row + 1) * sq
            _strip(mb, gr, [p + r * a + d * t0, p + r * a + d * t1], [p + r * (a + sq) + d * t0, p + r * (a + sq) + d * t1],
                   p.z)


def crossing_stations(cl: Centerline, osm: dict) -> list[float]:
    """Ülekäigurajad trassil: OSM crossing sõlmed ja footway=crossing jooned, mis ristuvad keskjoonega."""
    cand = []
    for pt in osm.get("points", []):
        if pt["kind"] == "crossing":
            i, dist, _ = cl.nearest(pt["x"], pt["y"])
            if dist < cl.w[i] / 2 + 1.0:
                cand.append(i)
    for ln in osm.get("lines", []):
        if ln["kind"] != "crossing":
            continue
        xy = np.array(ln["xy"])
        dense = []
        for a, b in zip(xy[:-1], xy[1:]):
            k = max(2, int(np.hypot(*(b - a)) / 0.5))
            dense += [a + (b - a) * t for t in np.linspace(0, 1, k)]
        best = min((cl.nearest(q[0], q[1]) for q in dense), key=lambda t: t[1])
        if best[1] < 1.0:
            cand.append(best[0])
    out: list[float] = []
    for i in sorted(set(cand)):
        s = float(cl.s[i])
        if cl.surf[i] != "ASPHALT":
            continue
        if not out or min(abs(s - o) for o in out) > 8.0:
            out.append(s)
    return out


# --- inventar ----------------------------------------------------------------------------------
def lamp(mb, base: Vector, toward: Vector, old_town: bool) -> None:
    t = Vector((toward.x, toward.y, 0)).normalized()
    if old_town:  # ajaloolise laterna stiilis, 4,2 m
        mb.cyl(base, 0.075, 0.45, "metall_tume", 8, 0.055)
        mb.cyl(base + UP * 0.45, 0.042, 3.25, "metall_tume", 8, 0.035)
        top = base + UP * 3.7
        mb.cyl(top, 0.12, 0.08, "metall_tume", 6)
        mb.cyl(top + UP * 0.08, 0.16, 0.42, "lamp_klaas", 6, 0.22)
        mb.cyl(top + UP * 0.5, 0.25, 0.18, "metall_tume", 6, 0.02)
    else:  # tänavavalgusti, 8 m, käpp 1,6 m tee poole
        mb.cyl(base, 0.1, 8.0, "metall_hall", 8, 0.06)
        a = base + UP * 7.8
        b = a + t * 1.6 + UP * 0.25
        mb.tube(a, b, 0.04, "metall_hall")
        mb.box(b + t * 0.3, (0.32, 0.7, 0.12), "metall_hall", t)
        mb.box(b + t * 0.3 - UP * 0.07, (0.26, 0.6, 0.02), "lamp_klaas", t)


def sign_post(mb, base: Vector, nf: Vector, kinds: list[str], height=2.3, size=0.7) -> None:
    mb.cyl(base, 0.035, height + size * (len(kinds) - 0.5) + 0.05, "metall_hall", 6)
    for k, name in enumerate(kinds):
        c = base + UP * (height + k * (size + 0.05)) - Vector((nf.x, nf.y, 0)).normalized() * -0.05
        mb.plate(c, nf, shape(SIGN_SHAPE[name], size), sign_cell(name), "margid", "silt_taga")


def signals(mb, base: Vector, nf: Vector) -> None:
    nf = Vector((nf.x, nf.y, 0)).normalized()
    mb.cyl(base, 0.06, 3.2, "metall_tume", 8)
    head = base + UP * 3.0 + nf * 0.15
    mb.box(head, (0.32, 0.25, 0.95), "foor_must", nf)
    a = (-nf).cross(UP).normalized()
    for k, m in enumerate(("foor_punane", "foor_kollane", "foor_roheline")):
        c = head + nf * 0.13 + UP * (0.3 - k * 0.3)
        disc = [c + a * 0.1 * math.cos(2 * math.pi * j / 10) + UP * 0.1 * math.sin(2 * math.pi * j / 10)
                for j in range(10)]
        mb.face(disc, m)


def bench(mb, base: Vector, fwd: Vector) -> None:
    f = Vector((fwd.x, fwd.y, 0)).normalized()
    r = Vector((f.y, -f.x, 0))
    for side in (-0.7, 0.7):
        mb.box(base + r * side + UP * 0.22, (0.06, 0.45, 0.44), "metall_tume", f)
    mb.box(base + UP * 0.46, (1.7, 0.45, 0.05), "pink_puit", f)
    mb.box(base - f * 0.22 + UP * 0.72, (1.7, 0.05, 0.38), "pink_puit", f)


def waste_bin(mb, base: Vector) -> None:
    mb.cyl(base, 0.22, 0.85, "metall_tume", 10, 0.25)


def barrier(mb, gr: Ground, xy, kind: str) -> int:
    pts = [Vector((x, y, gr.z(x, y, 0.0))) for x, y in xy]
    n = 0
    for a, b in zip(pts[:-1], pts[1:]):
        L = (b - a).length
        if L < 0.2:
            continue
        steps = max(1, int(L / 3.0))
        for k in range(steps):
            p = a.lerp(b, k / steps)
            q = a.lerp(b, (k + 1) / steps)
            f = (q - p)
            f.z = 0
            mid = (p + q) / 2
            if kind == "wall":
                mb.box(mid + UP * 0.6, (0.45, f.length + 0.02, 1.6), "myyr_kivi", f)
            elif kind == "hedge":
                mb.box(mid + UP * 0.6, (0.8, f.length + 0.05, 1.3), "hekk", f)
            else:
                mb.box(p + UP * 0.6, (0.08, 0.08, 1.3), "aed_puit", f)
                mb.box(mid + UP * 0.35, (0.03, f.length, 0.12), "aed_puit", f)
                mb.box(mid + UP * 0.95, (0.03, f.length, 0.12), "aed_puit", f)
            n += 1
    return n


def place_inventory(cl: Centerline, gr: Ground, osm: dict, crossings: list[float], lamp_step=30.0,
                    max_dist=40.0) -> tuple[MeshBuilder, dict]:
    mb = MeshBuilder()
    stats = {"valgustid": 0, "margid": 0, "foorid": 0, "pingid": 0, "prygikastid": 0, "aiad_m": 0}

    def curb_pos(s, side=1.0, extra=0.5):
        p, d, r, w, surf = cl.frame(s)
        q = p + r * side * (w / 2 + KERB_W + extra)
        q.z = gr.z(q.x, q.y, p.z)
        return q, d, r, surf

    # valgustid: OSM-ist, kui neid on piisavalt; muidu iga lamp_step järel paremal
    osm_lamps = [pt for pt in osm.get("points", []) if pt["kind"] == "lamp"]
    near_lamps = []
    for pt in osm_lamps:
        i, dist, side = cl.nearest(pt["x"], pt["y"])
        if dist < 20:
            near_lamps.append((pt, i, dist, side))
    if len(near_lamps) >= 10:
        for pt, i, dist, side in near_lamps:
            w = cl.w[i]
            p = Vector((pt["x"], pt["y"], 0.0))
            sgn = 1.0 if side >= 0 else -1.0
            r = Vector((cl.ty[i], -cl.tx[i], 0))
            if dist < w / 2 + KERB_W + 0.3:  # tee peale märgitud -> kõnniteele
                c = Vector((cl.x[i], cl.y[i], 0))
                p = c + r * sgn * (w / 2 + KERB_W + 0.5)
            p.z = gr.z(p.x, p.y, float(cl.z[i]))
            if gr.in_building(p, 0.3):
                continue
            lamp(mb, p, -r * sgn, cl.surf[i] == "SETT")
            stats["valgustid"] += 1
    else:
        s = 10.0
        while s < cl.total:
            q, d, r, surf = curb_pos(s)
            if not gr.in_building(q, 0.3):
                lamp(mb, q, -r, surf == "SETT")
                stats["valgustid"] += 1
            s += lamp_step

    # ülekäiguraja märgid mõlemal pool, näoga vastutulevale liiklusele
    for s0 in crossings:
        for side in (1.0, -1.0):
            q, d, r, _ = curb_pos(s0 - 1.0, side, 0.4)
            if not gr.in_building(q, 0.2):
                sign_post(mb, q, -d, ["crossing"])
                stats["margid"] += 1

    # OSM märgid, foorid, pingid, prügikastid
    for pt in osm.get("points", []):
        kind = pt["kind"]
        i, dist, side = cl.nearest(pt["x"], pt["y"])
        if dist > max_dist:
            continue
        d = Vector((cl.tx[i], cl.ty[i], 0))
        r = Vector((d.y, -d.x, 0))
        w = cl.w[i]
        c = Vector((cl.x[i], cl.y[i], float(cl.z[i])))
        p = Vector((pt["x"], pt["y"], 0.0))
        if kind in ("sign", "stop", "give_way", "signals"):
            if dist > 15:
                continue
            on_route = dist < w / 2 + 1.0
            if on_route:
                p = c + r * (w / 2 + KERB_W + 0.4)
                nf = -d
            elif kind == "sign":
                nf = -d if side > 0 else d
            else:  # kõrvaltänava märk: esikülg kõrvaltänava poole
                nf = Vector((p.x - c.x, p.y - c.y, 0)).normalized()
            p.z = gr.z(p.x, p.y, c.z)
            if gr.in_building(p, 0.2):
                continue
            if kind == "signals":
                signals(mb, p, nf)
                stats["foorid"] += 1
            else:
                sign_post(mb, p, nf, [sign_kind(pt["tags"], kind)])
                stats["margid"] += 1
        elif kind in ("bench", "bin"):
            if dist < w / 2 + KERB_W + 0.3:
                continue
            p.z = gr.z(p.x, p.y, c.z)
            if gr.in_building(p, 0.2):
                continue
            if kind == "bench":
                bench(mb, p, Vector((c.x - p.x, c.y - p.y, 0)))
                stats["pingid"] += 1
            else:
                waste_bin(mb, p)
                stats["prygikastid"] += 1

    for ln in osm.get("lines", []):
        if ln["kind"] not in ("fence", "wall", "hedge"):
            continue
        xy = ln["xy"]
        if min(cl.nearest(x, y)[1] for x, y in xy[:: max(1, len(xy) // 8)] + [xy[-1]]) > 60:
            continue
        stats["aiad_m"] += 3 * barrier(mb, gr, xy, ln["kind"])
    return mb, stats


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="street_ac.py")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--textures", required=True, type=Path)
    ap.add_argument("--save", required=True, type=Path)
    ap.add_argument("--start-s", type=float, default=0.0)
    a = ap.parse_args(argv)

    csv_path = a.out / "teelint_keskjoon.csv"
    if not csv_path.exists():
        log(f"{csv_path.name} puudub, märgistust ja inventari ei lisa")
        save(a.save)
        return
    cl = Centerline(csv_path)
    osm_path = a.out / "osm_objektid_local.json"
    osm = json.loads(osm_path.read_text(encoding="utf-8")) if osm_path.exists() else {}
    if not osm:
        log("osm_objektid_local.json puudub: valgustid protseduuriliselt, ülekäiguradu pole")
    mats = make_materials(a.textures)
    gr = Ground()

    mb = MeshBuilder()
    nd = center_dashes(mb, gr, cl)
    xs = crossing_stations(cl, osm)
    for s0 in xs:
        zebra(mb, gr, cl, s0)
    start_line(mb, gr, cl, a.start_s)
    mb.to_object("margistus", get_collection("Margid"), mats)
    log(f"teemärgistus: {nd} keskjoone kriipsu, {len(xs)} ülekäigurada, start-finiš s={a.start_s:.0f} m")

    inv, stats = place_inventory(cl, gr, osm, xs)
    inv.to_object("inventar", get_collection("Inventar"), mats)
    log("inventar: " + ", ".join(f"{k} {v}" for k, v in stats.items()))
    save(a.save)


if __name__ == "__main__":
    main(script_args())
