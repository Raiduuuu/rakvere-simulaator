"""Eelvaatepildid stseenist: üks linnulennuvaade ja mõni vaade trassilt (Cycles, GPU).

blender -b rakvere.blend -P render_preview.py -- --out <kaust> --route <route_centerline_3301.geojson>
    --origin <origin.json> [--res 1920x1080] [--samples 96] [--points 0.21,0.45,0.79]

Kaamerad paigutatakse trassi keskjoone järgi (EPSG:3301 -> origin.json lokaalraam),
kõrgus võetakse kiirega maapinnalt/teelindilt. Valgus: päike + Nishita taevas.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import enable_gpu, log, mesh_objects, script_args, world_bbox  # noqa: E402


# --- trass --------------------------------------------------------------------
def load_route(route: Path, origin: Path) -> list[Vector]:
    o = json.loads(origin.read_text(encoding="utf-8"))
    gj = json.loads(route.read_text(encoding="utf-8"))
    coords = gj["features"][0]["geometry"]["coordinates"]
    return [Vector((e - o["x0_easting"], n - o["y0_northing"], 0.0)) for e, n in coords[:]]


def resample(pts: list[Vector], step: float = 1.0) -> tuple[list[Vector], float]:
    out = [pts[0].copy()]
    for a, b in zip(pts, pts[1:]):
        d = (b - a).length
        k = max(1, int(d / step))
        out += [a.lerp(b, i / k) for i in range(1, k + 1)]
    length = sum((b - a).length for a, b in zip(out, out[1:]))
    return out, length


def at_distance(pts: list[Vector], s: float) -> Vector:
    """Punkt kaugusel s (m) trassi algusest, suletud ringil ümber alguse."""
    total = sum((b - a).length for a, b in zip(pts, pts[1:]))
    s %= total
    acc = 0.0
    for a, b in zip(pts, pts[1:]):
        d = (b - a).length
        if acc + d >= s:
            return a.lerp(b, (s - acc) / d if d else 0.0)
        acc += d
    return pts[-1].copy()


def ground_z(xy: Vector, depsgraph, default: float) -> float:
    hit, loc, *_ = bpy.context.scene.ray_cast(depsgraph, Vector((xy.x, xy.y, 2000.0)), Vector((0, 0, -1)))
    return loc.z if hit else default


# --- valgus, materjalid --------------------------------------------------------
def setup_world(sun_elev: float, sun_azim: float) -> None:
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.35
    try:
        sky = nt.nodes.new("ShaderNodeTexSky")
        for t in ("NISHITA", "MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "PREETHAM"):
            try:
                sky.sky_type = t
                break
            except TypeError:
                continue
        if hasattr(sky, "sun_elevation"):
            sky.sun_elevation = math.radians(sun_elev)
            sky.sun_rotation = math.radians(sun_azim)
        if hasattr(sky, "sun_disc"):
            sky.sun_disc = False  # päikese annab päikeselamp
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    except Exception as e:  # noqa: BLE001
        log(f"taevas: lihtne värv ({e})")
        bg.inputs["Color"].default_value = (0.55, 0.7, 0.95, 1)
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    sun_data = bpy.data.lights.new("Paike", "SUN")
    sun_data.energy = 4.0
    sun_data.angle = math.radians(1.5)
    sun = bpy.data.objects.new("Paike", sun_data)
    scene.collection.objects.link(sun)
    # päike tuleb suunast (azim, elev); valgus kiirgab -Z suunas
    el, az = math.radians(sun_elev), math.radians(sun_azim)
    d = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    sun.rotation_euler = d.to_track_quat("Z", "Y").to_euler()


def simple_material(name: str, rgb, rough: float = 0.8) -> bpy.types.Material:
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1)
        bsdf.inputs["Roughness"].default_value = rough
    return m


def tidy_materials() -> None:
    road = simple_material("Rada_Asfalt", (0.09, 0.09, 0.095), 0.9)
    for o in mesh_objects("Rada"):
        if not o.data.materials or all(m is None for m in o.data.materials):
            o.data.materials.clear()
            o.data.materials.append(road)
    # OBJ-i MTL materjalid on läikivad (Ks); tee kõik matimaks
    for m in bpy.data.materials:
        if m.use_nodes and m.node_tree:
            b = m.node_tree.nodes.get("Principled BSDF")
            if b:
                b.inputs["Roughness"].default_value = max(b.inputs["Roughness"].default_value, 0.75)
                for key in ("Specular IOR Level", "Specular"):
                    if key in b.inputs:
                        b.inputs[key].default_value = min(b.inputs[key].default_value, 0.3)


def hide_non_render() -> None:
    for o in bpy.data.objects:
        if o.type == "MESH" and (len(o.data.polygons) == 0 or o.name.startswith("1WALL")):
            o.hide_render = True  # LiDAR punktipilv, nähtamatud põrkeseinad
    col = bpy.data.collections.get("HeroHigh")
    if col:
        col.hide_render = True


# --- kaamerad ------------------------------------------------------------------
def add_camera(name: str, loc: Vector, target: Vector, lens: float) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens
    cam_data.clip_start = 0.2
    cam_data.clip_end = 6000.0
    cam = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = loc
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    return cam


def render(cam: bpy.types.Object, path: Path) -> None:
    scene = bpy.context.scene
    scene.camera = cam
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    log(f"pilt: {path.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--route", type=Path, required=True)
    ap.add_argument("--origin", type=Path, required=True)
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--points", default="0.21,0.45,0.79", help="trassi osad (0..1) maapinnalähedasteks vaadeteks")
    ap.add_argument("--sun", default="28,215", help="päikese kõrgus,asimuut kraadides (asimuut põhjast päripäeva)")
    a = ap.parse_args(script_args())
    a.out.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    log(f"renderdus: {enable_gpu()}")
    w, h = (int(v) for v in a.res.lower().split("x"))
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.cycles.samples = a.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass

    hide_non_render()
    tidy_materials()
    elev, azim = (float(v) for v in a.sun.split(","))
    setup_world(elev, azim)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    ground = mesh_objects("MaRu") or [o for o in bpy.data.objects if o.type == "MESH"]
    lo, hi = world_bbox(ground)
    z_mid = (lo[2] + hi[2]) / 2

    pts, length = resample(load_route(a.route, a.origin), 1.0)
    for p in pts:
        p.z = ground_z(p, depsgraph, z_mid)
    log(f"trass {length:.0f} m, {len(pts)} punkti")
    center = sum(pts, Vector()) / len(pts)

    # 1) linnulennuvaade edelast
    span = max(hi[0] - lo[0], hi[1] - lo[1])
    eye = center + Vector((-0.55 * span, -0.75 * span, 0.55 * span))
    render(add_camera("Kaamera_ylevaade", eye, center, 50), a.out / "01_ylevaade.png")

    # 2) madal drooni vaade trassi kohal
    render(add_camera("Kaamera_droon", center + Vector((-180, -220, 140)), center, 35), a.out / "02_droon.png")

    # 3..) jälituskaamera trassil (8 m taga, 3 m kõrgusel, vaatab 30 m ette)
    for i, f in enumerate(float(v) for v in a.points.split(",")):
        s = f * length
        here = at_distance(pts, s)
        behind = at_distance(pts, s - 8.0)
        ahead = at_distance(pts, s + 30.0)
        eye = Vector((behind.x, behind.y, behind.z + 3.0))
        tgt = Vector((ahead.x, ahead.y, ahead.z + 1.0))
        render(add_camera(f"Kaamera_rada_{i + 1}", eye, tgt, 24), a.out / f"{i + 3:02d}_rada_{int(f * 100):02d}pct.png")
        log(f"  vaade {f:.2f}: E={here.x:+.0f} N={here.y:+.0f} z={here.z:.1f}")


if __name__ == "__main__":
    main()
