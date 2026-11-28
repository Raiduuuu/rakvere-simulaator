"""Tee rajast sõidetav AC rada: teepinna materjalid, maastik tee alla, AC tühjad objektid.

    blender -b rakvere.blend -P blender/headless/track_ac.py -- --out <torustiku out> \
        --textures <kaust> --save rakvere.blend [--tex-res 1024]

1. Tekstuurid (numpy, korduvad 4 m mustrina nagu teelindi UV): asfalt, graniitsillutis,
   äärekivi, kõnnitee; igaühel diffuse + normal map. Materjalid teelindi OBJ nimede järgi
   (asfalt, graniitsillutis, aarekivi, konnitee).
2. DTM surutakse teelindi alla (sõidutee + kõnnitee jalajälg -0,25 m, servast 3 m sujuv
   üleminek), et maapind ei paistaks läbi tee. Maastik nimetatakse 1GRASS_maastik.
3. AC tühjad objektid kollektsiooni "AC" keskjoone järgi (teelint_keskjoon.csv):
   AC_START_0..N, AC_PIT_0..N, AC_HOTLAP_START_0, AC_TIME_0_L/R. Y-telg sõidusuunas, Z üles.
4. Nähtamatud põrkeseinad 1WALL_* kõnniteede taga (3 m kõrged), et autoga majja ei sõidaks.
5. --ac-dir korral: ui/ui_track.json, ui/outline.png, map.png ja data/map.ini.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

from _common import get_collection, log, mesh_objects, save, script_args  # noqa: E402

sys.path.insert(0, str(HERE.parent.parent))  # repo juur: rakvere.geom2d (ainult numpy)
from rakvere.geom2d import untangle  # noqa: E402

TILE_M = 4.0  # ribbon.RibbonParams.uv_tile_m


# --- korduvad (perioodilised) mustrid -------------------------------------------
def _noise(n: int, scale_px: float, rng: np.random.Generator) -> np.ndarray:
    """Perioodiline müra: valge müra FFT-s Gaussi filtriga, normeeritud 0..1."""
    f = np.fft.fft2(rng.standard_normal((n, n)))
    k = np.fft.fftfreq(n)
    kk = k[:, None] ** 2 + k[None, :] ** 2
    f *= np.exp(-kk * (math.pi * scale_px) ** 2 * 2)
    a = np.real(np.fft.ifft2(f))
    a -= a.min()
    return a / (a.max() + 1e-9)


def _normal_from_height(h: np.ndarray, strength: float) -> np.ndarray:
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * strength
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * strength
    nz = np.ones_like(h)
    ln = np.sqrt(dx * dx + dy * dy + nz * nz)
    return np.stack([(-dx / ln + 1) / 2, (-dy / ln + 1) / 2, (nz / ln + 1) / 2], -1)


def asphalt(n: int, rng) -> tuple[np.ndarray, np.ndarray, float]:
    coarse = _noise(n, n / 8, rng)
    mid = _noise(n, n / 64, rng)
    grain = rng.random((n, n))
    stones = (grain > 0.985).astype(float) * rng.random((n, n))
    # väärtused sRGB-s (PNG): asfalt ~0,3, kulunud kohad heledamad, üksikud heledad killud
    v = 0.25 + 0.07 * coarse + 0.05 * mid + 0.06 * grain ** 3 + 0.2 * stones
    rgb = np.stack([v, v, v * 1.04], -1)
    h = 0.6 * mid + 0.4 * grain
    return rgb, _normal_from_height(h, 1.5), 0.88


def sett(n: int, rng, per_tile: int = 32) -> tuple[np.ndarray, np.ndarray, float]:
    """Graniitsillutis: 12,5 cm kivid ridades, iga teine rida pool kivi nihkes."""
    px = n // per_tile
    yy, xx = np.mgrid[0:n, 0:n]
    row = yy // px
    xs = (xx + (row % 2) * (px // 2)) % n
    col = xs // px
    u = (xs % px) / px - 0.5
    v = (yy % px) / px - 0.5
    # kivi kuju: ümarnurkne ruut, servas vuuk
    d = np.maximum(np.abs(u), np.abs(v)) + 0.06 * np.hypot(u, v)
    gap = 0.46
    inside = d < gap
    dome = np.clip(1 - (d / gap) ** 4, 0, 1)
    sid = (row * 131 + col * 31) % (per_tile * per_tile)
    tint_tab = rng.random((per_tile * per_tile, 3))
    base = 0.42 + 0.22 * tint_tab[sid, 0]
    pink = 0.06 * tint_tab[sid, 1]
    speck = _noise(n, 1.2, rng)
    val = base + 0.10 * (speck - 0.5)
    rgb = np.stack([val + pink, val, val - 0.01 + 0.02 * tint_tab[sid, 2]], -1)
    grout = np.array([0.24, 0.23, 0.21])
    rgb = np.where(inside[..., None], rgb, grout)
    h = np.where(inside, 0.6 + 0.4 * dome + 0.05 * speck, 0.0)
    return np.clip(rgb, 0, 1), _normal_from_height(h, 6.0), 0.7


def kerb(n: int, rng) -> tuple[np.ndarray, np.ndarray, float]:
    speck = _noise(n, 1.0, rng)
    big = _noise(n, n / 16, rng)
    val = 0.62 + 0.10 * (speck - 0.5) + 0.06 * (big - 0.5)
    rgb = np.stack([val, val, val * 0.98], -1)
    return rgb, _normal_from_height(0.3 * speck, 1.0), 0.65


def sidewalk(n: int, rng) -> tuple[np.ndarray, np.ndarray, float]:
    """Betoonplaadid 50 x 50 cm."""
    plates = int(TILE_M / 0.5)
    px = n // plates
    yy, xx = np.mgrid[0:n, 0:n]
    seam = ((xx % px) < 2) | ((yy % px) < 2)
    big = _noise(n, n / 10, rng)
    speck = rng.random((n, n))
    val = 0.56 + 0.06 * (big - 0.5) + 0.04 * (speck - 0.5)
    val = np.where(seam, 0.32, val)
    rgb = np.stack([val, val * 0.99, val * 0.96], -1)
    h = np.where(seam, 0.0, 1.0) + 0.1 * speck
    return rgb, _normal_from_height(h, 2.0), 0.8


SURFACES = {  # OBJ materjal -> generaator
    "asfalt": asphalt,
    "graniitsillutis": sett,
    "aarekivi": kerb,
    "konnitee": sidewalk,
}


def save_png(name: str, rgb: np.ndarray, folder: Path, non_color: bool = False) -> bpy.types.Image:
    h, w = rgb.shape[:2]  # rida 0 = pildi ülaserv
    img = bpy.data.images.get(name) or bpy.data.images.new(name, w, h, alpha=False)
    if tuple(img.size) != (w, h):
        img.scale(w, h)
    rgba = np.concatenate([rgb[::-1], np.ones((h, w, 1))], -1).astype(np.float32)
    img.pixels.foreach_set(rgba.ravel())
    folder.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(folder / f"{name}.png")
    img.file_format = "PNG"
    img.save()
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    return img


def textured_material(mat: bpy.types.Material, diffuse, normal, rough: float) -> None:
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = diffuse
    ntex = nt.nodes.new("ShaderNodeTexImage")
    ntex.image = normal
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    for node, x, y in ((tex, -600, 300), (ntex, -800, -200), (nmap, -400, -200), (bsdf, -150, 200), (out, 200, 200)):
        node.location = (x, y)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Roughness"].default_value = rough
    for key in ("Specular IOR Level", "Specular"):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = 0.3
            break


def make_materials(tex_dir: Path, res: int) -> list[str]:
    done = []
    rng = np.random.default_rng(3301)
    for mname, gen in SURFACES.items():
        mats = [m for m in bpy.data.materials if m.name == mname or m.name.startswith(mname + ".")]
        if not mats:
            continue
        rgb, nrm, rough = gen(res, rng)
        dif = save_png(f"rada_{mname}_diffuse", rgb, tex_dir)
        nor = save_png(f"rada_{mname}_normal", nrm, tex_dir, non_color=True)
        for m in mats:
            textured_material(m, dif, nor, rough)
        done.append(mname)
    return done


# --- maastik tee alla ----------------------------------------------------------
def road_bvh() -> BVHTree | None:
    verts, polys = [], []
    for o in mesh_objects("Rada"):
        me = o.data
        base = len(verts)
        mw = o.matrix_world
        verts += [mw @ v.co for v in me.vertices]
        polys += [[base + i for i in p.vertices] for p in me.polygons]
    return BVHTree.FromPolygons(verts, polys) if polys else None


def conform_terrain(dtm: bpy.types.Object, bvh: BVHTree, depth: float = 0.25, blend_m: float = 3.0,
                    slope: float = 0.4) -> int:
    me = dtm.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    mw, inv = dtm.matrix_world, dtm.matrix_world.inverted()
    down = Vector((0, 0, -1))
    changed = 0
    for i in range(n):
        w = mw @ Vector(co[i])
        hit = bvh.ray_cast(Vector((w.x, w.y, w.z + 30.0)), down, 60.0)
        if hit[0] is not None:
            target = hit[0].z - depth
        else:
            loc, _, _, _ = bvh.find_nearest(w, blend_m + 5.0)
            if loc is None:
                continue
            dh = math.hypot(loc.x - w.x, loc.y - w.y)
            if dh > blend_m:
                continue
            target = loc.z - depth + slope * dh
        if w.z > target:
            co[i] = (inv @ Vector((w.x, w.y, target)))[:]
            changed += 1
    me.vertices.foreach_set("co", co.ravel())
    me.update()
    return changed


# --- AC tühjad objektid ---------------------------------------------------------
def load_centerline(path: Path) -> list[tuple[float, float, float, float, float]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((float(r["s_m"]), float(r["x"]), float(r["y"]), float(r["z"]), float(r["width_m"])))
    return rows


def frame_at(cl, s: float):
    """(asukoht, suund, laius) kaugusel s, suletud ringil."""
    total = cl[-1][0] + (cl[1][0] - cl[0][0])
    s %= total
    i = max(0, min(len(cl) - 1, int(round(s / (cl[1][0] - cl[0][0])))))
    j = (i + 1) % len(cl)
    p = Vector(cl[i][1:4])
    d = Vector((cl[j][1] - cl[i][1], cl[j][2] - cl[i][2], 0)).normalized()
    return p, d, cl[i][4]


def add_empty(name: str, loc: Vector, fwd: Vector, col: bpy.types.Collection) -> bpy.types.Object:
    o = bpy.data.objects.get(name)
    if o is None:
        o = bpy.data.objects.new(name, None)
        col.objects.link(o)
    o.empty_display_type = "ARROWS"
    o.empty_display_size = 2.0
    # lokaalne Y = sõidusuund, Z = üles (AC ootab nii Blenderist FBX-i -Z ette / Y üles teisendusega)
    y = fwd.normalized()
    z = Vector((0, 0, 1))
    x = y.cross(z).normalized()
    o.matrix_world = Matrix((
        (x.x, y.x, z.x, loc.x),
        (x.y, y.y, z.y, loc.y),
        (x.z, y.z, z.z, loc.z),
        (0, 0, 0, 1),
    ))
    return o


def place_ac_objects(cl, start_s: float = 0.0, slots: int = 4) -> list[str]:
    """Stardirivi (vasak/parem vaheldumisi, 8 m vahega), boksid stardi taga, kuumringi algus."""
    col = get_collection("AC")
    up = Vector((0, 0, 0.5))
    out = []
    spots = [("AC_HOTLAP_START_0", start_s - 150.0, 0.0)]
    for i in range(slots):
        lat = (-1.4 if i % 2 == 0 else 1.4)
        spots.append((f"AC_START_{i}", start_s - 8.0 * i, lat))
        spots.append((f"AC_PIT_{i}", start_s - 8.0 * slots - 10.0 - 8.0 * i, lat))
    for name, s, lat in spots:
        p, d, _ = frame_at(cl, s)
        side = d.cross(Vector((0, 0, 1))).normalized()
        add_empty(name, p + side * lat + up, d, col)
        out.append(name)
    p, d, w = frame_at(cl, start_s + 5.0)
    side = d.cross(Vector((0, 0, 1))).normalized()  # paremale
    off = w / 2 + 2.6  # üle kõnnitee
    add_empty("AC_TIME_0_L", p - side * off + Vector((0, 0, 1.0)), d, col)
    add_empty("AC_TIME_0_R", p + side * off + Vector((0, 0, 1.0)), d, col)
    return out + ["AC_TIME_0_L", "AC_TIME_0_R"]


# --- põrkeseinad -------------------------------------------------------------------
def build_walls(cl, behind_m: float = 2.7, height: float = 3.0, chunk: int = 100) -> int:
    """1WALL_<pool>_<nr>: vertikaalne lint keskjoonest w/2 + behind_m kaugusel mõlemal pool."""
    col = get_collection("Seinad")
    mat = bpy.data.materials.get("sein_nahtamatu") or bpy.data.materials.new("sein_nahtamatu")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Alpha"].default_value = 0.0
    for attr, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
        try:
            setattr(mat, attr, val)
            break
        except (AttributeError, TypeError):
            continue
    pts, tang = [], []
    for i in range(len(cl)):
        p, d, w = frame_at(cl, cl[i][0])
        pts.append((p, d.cross(Vector((0, 0, 1))).normalized(), w))
        tang.append((d.x, d.y))
    tang = np.array(tang)
    ds = cl[1][0] - cl[0][0]
    n = 0
    for side_name, sign in (("P", 1.0), ("V", -1.0)):
        line = np.array([tuple(p + side * sign * (w / 2 + behind_m)) for p, side, w in pts])
        # kitsa kurvi siseküljel keerduks sein silmusena üle tee -> lõika silmus ära
        line, nfix = untangle(line, tang, closed=True, window=max(int(round(30.0 / ds)), 4))
        if nfix:
            log(f"põrkesein {side_name}: {nfix} sisekurvi silmust eemaldatud")
        line = np.vstack([line, line[:1]])  # suletud ring
        for k, a in enumerate(range(0, len(line) - 1, chunk)):
            seg = line[a:min(a + chunk + 1, len(line))]
            verts, faces = [], []
            for j, (qx, qy, qz) in enumerate(seg):
                verts += [(qx, qy, qz - 1.0), (qx, qy, qz + height)]
                if j:
                    b = 2 * j
                    # normaal tee poole: AC sein põrgatab ainult esikülje poolt, tagant sõidab läbi
                    faces.append((b - 2, b - 1, b + 1, b) if sign > 0 else (b - 2, b, b + 1, b - 1))
            name = f"1WALL_{side_name}_{k:03d}"
            old = bpy.data.objects.get(name)
            if old:
                bpy.data.objects.remove(old, do_unlink=True)
            me = bpy.data.meshes.new(name)
            me.from_pydata(verts, [], faces)
            me.materials.append(mat)
            ob = bpy.data.objects.new(name, me)
            col.objects.link(ob)
            n += 1
    return n


# --- AC ui ja minikaart --------------------------------------------------------------
def write_ui(cl, ac_dir: Path, info: dict | None = None, margin: int = 20) -> None:
    import json

    xs = np.array([r[1] for r in cl])
    ys = np.array([r[2] for r in cl])
    length = cl[-1][0] + (cl[1][0] - cl[0][0])
    widths = sorted({r[4] for r in cl})
    area = 0.5 * float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))  # >0: vastupäeva
    ui = {
        "name": "Rakvere vanalinn",
        "description": "Rakvere vanalinna ring: Tallinna, Kreutzwaldi, Vallikraavi, Tõusu ja graniitsillutisega Pikk tänav. "
                       "Geomeetria Maa- ja Ruumiameti DTM, LiDAR, LOD2 ja ortofoto põhjal.",
        "tags": ["street", "city", "estonia", "circuit"],
        "geotags": ["59.3466 N", "26.3557 E"],
        "country": "Estonia",
        "city": "Rakvere",
        "length": f"{length:.0f}",
        "width": f"{widths[0]:.0f}-{widths[-1]:.0f}",
        "pitboxes": "4",
        "run": "counter-clockwise" if area > 0 else "clockwise",
        "author": "Rakvere simulaator",
        "version": "0.2",
    }
    ui.update(info or {})
    (ac_dir / "ui").mkdir(parents=True, exist_ok=True)
    (ac_dir / "data").mkdir(parents=True, exist_ok=True)
    (ac_dir / "ui" / "ui_track.json").write_text(json.dumps(ui, ensure_ascii=False, indent=2), encoding="utf-8")

    # map.png 1 px = 1 m. AC maailm (FBX Y üles, -Z ette): X = x, Z = -y.
    w = int(np.ceil(xs.max() - xs.min())) + 2 * margin
    h = int(np.ceil(ys.max() - ys.min())) + 2 * margin
    xo, zo = -xs.min() + margin, ys.max() + margin
    px, pz = xs + xo, -ys + zo
    for name, size, thick in (("map.png", (w, h), 3.0), ("ui/outline.png", (w, h), 4.0)):
        img = np.zeros((size[1], size[0], 4), dtype=np.float32)
        loop_x = np.append(px, px[0])
        loop_z = np.append(pz, pz[0])
        for a in range(len(loop_x) - 1):
            seg = max(2, int(np.hypot(loop_x[a + 1] - loop_x[a], loop_z[a + 1] - loop_z[a]) * 2))
            for t in np.linspace(0, 1, seg):
                cx = loop_x[a] + t * (loop_x[a + 1] - loop_x[a])
                cz = loop_z[a] + t * (loop_z[a + 1] - loop_z[a])
                r0, r1 = int(cz - thick), int(cz + thick) + 1
                c0, c1 = int(cx - thick), int(cx + thick) + 1
                yy, xx = np.mgrid[max(r0, 0):min(r1, size[1]), max(c0, 0):min(c1, size[0])]
                m = (xx - cx) ** 2 + (yy - cz) ** 2 <= thick ** 2
                img[yy[m], xx[m]] = 1.0
        ib = bpy.data.images.new(name.replace("/", "_"), size[0], size[1], alpha=True)
        ib.pixels.foreach_set(img[::-1].ravel())
        ib.filepath_raw = str(ac_dir / name)
        ib.file_format = "PNG"
        ib.save()
        bpy.data.images.remove(ib)
    (ac_dir / "data" / "map.ini").write_text(
        "[PARAMETERS]\n"
        f"WIDTH={w}\nHEIGHT={h}\nMARGIN={margin}\nSCALE_FACTOR=1\n"
        f"X_OFFSET={xo:.2f}\nZ_OFFSET={zo:.2f}\nDRAWING_SIZE=10\n",
        encoding="utf-8",
    )


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="track_ac.py")
    ap.add_argument("--out", required=True, type=Path, help="torustiku out/ kaust (teelint_keskjoon.csv)")
    ap.add_argument("--textures", required=True, type=Path)
    ap.add_argument("--save", required=True, type=Path)
    ap.add_argument("--tex-res", type=int, default=1024)
    ap.add_argument("--start-s", type=float, default=0.0, help="stardijoon keskjoone kaugusel (m)")
    ap.add_argument("--ac-dir", type=Path, help="AC väljundkaust (ui/, map.png, data/map.ini)")
    a = ap.parse_args(argv)

    mats = make_materials(a.textures, a.tex_res)
    log(f"teepinna materjalid: {', '.join(mats) or 'teelindi materjale ei leitud'}")

    bvh = road_bvh()
    dtm = next((o for o in mesh_objects("MaRu") if "DTM" in o.name.upper() or "MAASTIK" in o.name.upper()), None)
    if bvh and dtm:
        n = conform_terrain(dtm, bvh)
        log(f"maastik tee alla: {n} tippu langetatud")
        dtm.name = "1GRASS_maastik"
    elif dtm is None:
        log("DTM puudub, maastikku ei muuda")

    csv_path = a.out / "teelint_keskjoon.csv"
    if csv_path.exists():
        cl = load_centerline(csv_path)
        log(f"AC objektid: {', '.join(place_ac_objects(cl, a.start_s))}")
        log(f"põrkeseinad: {build_walls(cl)} objekti (1WALL_*)")
        if a.ac_dir:
            write_ui(cl, a.ac_dir)
            log(f"AC ui ja minikaart -> {a.ac_dir}")
    else:
        log(f"{csv_path.name} puudub, AC tühjad objektid jäävad lisamata")
    save(a.save)


if __name__ == "__main__":
    main(script_args())
