"""Ehita .blend: torustiku väljund (MaRu, Rada) + hero-meshid.

    blender -b [alus.blend] -P blender/headless/build_scene.py -- --out <out> [--hero <kaust>] --save <fail.blend>

* MaRu ja Rada kollektsioonid laaditakse uuesti (blender/import_rakvere.py).
* Hero-meshid (obj/ply/fbx/glb kaustast --hero, rekursiivselt):
    *_2dgs.ply  -> HeroHigh (küpsetuse allikas, ei ekspordita)
    muu         -> Hero
  Kui sama nimega objekt on stseenis juba olemas (nt käsitsi joondatud alus.blend-is),
  jäetakse see alles ja faili ei impordita uuesti.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import bpy  # noqa: E402

from _common import get_collection, log, save, script_args  # noqa: E402

MESH_EXT = {".obj", ".ply", ".fbx", ".glb", ".gltf"}


def vertex_color_material(obj: bpy.types.Object) -> None:
    """2DGS mesh: tipuvärvid -> materjal (vaateaknas ja küpsetuses nähtav)."""
    me = obj.data
    attrs = getattr(me, "color_attributes", None)
    if not attrs or len(attrs) == 0 or len(me.materials) > 0:
        return
    name = attrs.active_color.name if attrs.active_color else attrs[0].name
    mat = bpy.data.materials.new(f"{obj.name}_vcol")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    attr = nt.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = name
    attr.location = (-300, 300)
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    me.materials.append(mat)


def import_mesh(path: Path, col: bpy.types.Collection) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    ext = path.suffix.lower()
    if ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=str(path), forward_axis="Y", up_axis="Z", import_colors="SRGB")
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
    if len(new) == 1:
        new[0].name = path.stem
    for o in new:
        if o.type == "MESH":
            vertex_color_material(o)
    return new


def import_heroes(hero_dir: Path) -> int:
    files = sorted(p for p in hero_dir.rglob("*") if p.suffix.lower() in MESH_EXT)
    if not files:
        return 0
    hero = get_collection("Hero")
    high = get_collection("HeroHigh")
    high.hide_render = True
    n = 0
    for p in files:
        if p.stem in bpy.data.objects:
            log(f"hero {p.stem}: on stseenis juba olemas, jätan alles")
            continue
        target = high if p.stem.endswith("_2dgs") else hero
        objs = import_mesh(p, target)
        n += len(objs)
        log(f"hero {p.name} -> {target.name} ({len(objs)} obj)")
    # küpsetuse allikat ei näidata vaateaknas (suur), see on ainult kiirte sihtmärk
    vl = bpy.context.view_layer.layer_collection.children.get("HeroHigh")
    if vl:
        vl.hide_viewport = True
    return n


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="build_scene.py")
    ap.add_argument("--out", required=True, type=Path, help="torustiku out/ kaust")
    ap.add_argument("--hero", type=Path)
    ap.add_argument("--save", required=True, type=Path)
    a = ap.parse_args(argv)

    import import_rakvere

    if not bpy.data.filepath:  # tühi algstseen: eemalda vaikimisi kuup, valgus, kaamera
        for name in ("Cube", "Light", "Camera"):
            o = bpy.data.objects.get(name)
            if o is not None:
                bpy.data.objects.remove(o, do_unlink=True)
    import_rakvere.main(a.out)
    if a.hero and a.hero.is_dir():
        log(f"hero-objekte imporditud: {import_heroes(a.hero)}")
    save(a.save)


if __name__ == "__main__":
    main(script_args())
