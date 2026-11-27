"""Küpseta fotogrammeetria värv LOD2 seintele (Cycles, Selected to Active).

    blender -b rakvere.blend -P blender/headless/bake_facades.py -- --textures <kaust> --save rakvere.blend

Iga allikobjekti kohta (HeroHigh, kui see on tühi, siis Hero):
  1. leiab LOD2 hooned (MaRu), mille seinad jäävad allika ümbrisesse (+ --margin);
  2. kopeerib need, liidab, eraldab seinad (LOD2_Sein) ja katused (LOD2_Katus), viskab põhjad ära;
  3. teeb seintele UV atlase (Smart UV Project) ja küpsetab allika värvi EMIT režiimis
     (valgus ei küpseta sisse) pildile <nimi>_diffuse.png; --normal lisab normal map'i;
  4. tulemus: Fassaadid/FASSAAD_<nimi> (+ KATUS_<nimi>); algsed LOD2 hooned peidetakse.

Eeldus: allikas on juba origin.json raamis (georef või käsitsi joondatud).
Kiir otsib pinda seinast kuni --cage meetrit väljapoole ja 2 x --cage sissepoole.
Kohad, kuhu kiir ei jõua (hoovipooled, fotodel puuduv), jäävad --fill värvi.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bmesh  # noqa: E402
import bpy  # noqa: E402

from _common import bbox_overlap, enable_gpu, get_collection, log, mesh_objects, save, script_args, world_bbox  # noqa: E402

WALL_MAT = "LOD2_Sein"
ROOF_MAT = "LOD2_Katus"


def has_material(o, name: str) -> bool:
    return any(s.material and s.material.name.split(".")[0] == name for s in o.material_slots)


def emission_source(mat: bpy.types.Material, obj: bpy.types.Object) -> None:
    """Pane materjali väljundisse Emission sama värviallikaga, mis Base Coloril oli."""
    mat.use_nodes = True
    nt = mat.node_tree
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")
    if any(n.name == "RK_bake_emit" for n in nt.nodes):
        return
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.name = "RK_bake_emit"
    src = None
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf and bsdf.inputs["Base Color"].is_linked:
        src = bsdf.inputs["Base Color"].links[0].from_socket
    elif bsdf:
        emit.inputs["Color"].default_value = bsdf.inputs["Base Color"].default_value
    elif obj.data.color_attributes:
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = obj.data.color_attributes[0].name
        src = vc.outputs["Color"]
    if src is not None:
        nt.links.new(src, emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])


def prepare_source(obj: bpy.types.Object) -> None:
    if not obj.material_slots:
        mat = bpy.data.materials.new(f"{obj.name}_src")
        obj.data.materials.append(mat)
    for s in obj.material_slots:
        if s.material:
            emission_source(s.material, obj)


def select_only(objs, active=None) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    if active is not None:
        bpy.context.view_layer.objects.active = active


def build_target(name: str, buildings: list[bpy.types.Object], col: bpy.types.Collection):
    """Hoonete koopiad -> üks seinaobjekt + üks katuseobjekt."""
    copies = []
    for b in buildings:
        c = b.copy()
        c.data = b.data.copy()
        col.objects.link(c)
        copies.append(c)
    select_only(copies, copies[0])
    if len(copies) > 1:
        bpy.ops.object.join()
    walls = bpy.context.view_layer.objects.active
    walls.name = f"FASSAAD_{name}"
    walls.data.name = walls.name
    # material_slots indeksid seina/katuse/põhja jaoks
    idx = {s.material.name.split(".")[0] if s.material else "": i for i, s in enumerate(walls.material_slots)}
    bm = bmesh.new()
    bm.from_mesh(walls.data)
    roof_faces = [f for f in bm.faces if f.material_index == idx.get(ROOF_MAT, -1)]
    drop = [f for f in bm.faces if f.material_index not in (idx.get(WALL_MAT, -1), idx.get(ROOF_MAT, -1))]
    bmesh.ops.delete(bm, geom=drop, context="FACES")
    bm.to_mesh(walls.data)
    bm.free()
    roofs = None
    if roof_faces:
        select_only([walls], walls)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="DESELECT")
        walls.active_material_index = idx[ROOF_MAT]
        bpy.ops.object.material_slot_select()
        bpy.ops.mesh.separate(type="SELECTED")
        bpy.ops.object.mode_set(mode="OBJECT")
        roofs = next(o for o in bpy.context.selected_objects if o is not walls)
        roofs.name = f"KATUS_{name}"
        roofs.data.name = roofs.name
    return walls, roofs


def uv_atlas(obj: bpy.types.Object) -> None:
    select_only([obj], obj)
    while obj.data.uv_layers:
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    obj.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.003, area_weight=0.0,
                             correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")


def new_image(name: str, res: int, color, non_color: bool = False) -> bpy.types.Image:
    old = bpy.data.images.get(name)
    if old:
        bpy.data.images.remove(old)
    img = bpy.data.images.new(name, res, res, alpha=False, float_buffer=False)
    img.generated_color = color
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    return img


def bake_material(obj: bpy.types.Object, name: str, diffuse: bpy.types.Image, normal: bpy.types.Image | None):
    mat = bpy.data.materials.new(f"FASSAAD_{name}")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.85
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = diffuse
    tex.location = (-400, 300)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    ntex = None
    if normal is not None:
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = normal
        ntex.location = (-600, -100)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-300, -100)
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat, tex, ntex


def do_bake(kind: str, sources, target, cage: float, margin_px: int) -> None:
    select_only(list(sources) + [target], target)
    kw = dict(type=kind, use_selected_to_active=True, cage_extrusion=cage, max_ray_distance=cage * 3,
              margin=margin_px, use_clear=False)
    if kind == "NORMAL":
        kw.update(normal_space="TANGENT")
    bpy.ops.object.bake(**kw)


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="bake_facades.py")
    ap.add_argument("--source", help="allika kollektsioon (vaikimisi HeroHigh, siis Hero)")
    ap.add_argument("--targets", default="MaRu", help="LOD2 hoonete kollektsioon")
    ap.add_argument("--margin", type=float, default=2.0, help="ümbrise laiendus hoonete valikul (m)")
    ap.add_argument("--res", type=int, default=4096)
    ap.add_argument("--cage", type=float, default=0.5)
    ap.add_argument("--normal", action="store_true", help="küpseta ka tangent-space normal map")
    ap.add_argument("--fill", default="0.45,0.43,0.40", help="värv, kuhu kiir ei jõua (lineaarne RGB)")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--textures", required=True, type=Path)
    ap.add_argument("--save", type=Path)
    a = ap.parse_args(argv)

    src_col = a.source or ("HeroHigh" if mesh_objects("HeroHigh") else "Hero")
    sources = mesh_objects(src_col)
    if not sources:
        log(f"küpsetusallikat pole ({src_col} tühi) -> jätan vahele")
        if a.save:
            save(a.save)
        return
    lc = bpy.context.view_layer.layer_collection.children.get(src_col)
    if lc:
        lc.hide_viewport = False

    buildings = [o for o in mesh_objects(a.targets) if has_material(o, WALL_MAT)]
    log(f"allikaid {len(sources)} ({src_col}), LOD2 hooneid {len(buildings)}")
    log(f"Cycles seade: {enable_gpu()}")
    scene = bpy.context.scene
    scene.cycles.samples = a.samples
    scene.render.bake.use_selected_to_active = True
    fill = tuple(float(x) for x in a.fill.split(",")) + (1.0,)
    a.textures.mkdir(parents=True, exist_ok=True)
    out_col = get_collection("Fassaadid")

    bboxes = {b.name: world_bbox([b]) for b in buildings}
    taken: set[str] = set()
    for src in sources:
        prepare_source(src)
        sb = world_bbox([src])
        # hoone läheb sellele allikale, millega ta kõige rohkem kattub (esimene võidab)
        picked = [b for b in buildings if b.name not in taken and bbox_overlap(bboxes[b.name], sb, a.margin) > 0]
        name = src.name.removesuffix("_2dgs")
        if not picked:
            log(f"{src.name}: ükski LOD2 hoone ei jää selle ümbrisesse, jätan vahele")
            continue
        taken.update(b.name for b in picked)
        walls, roofs = build_target(name, picked, out_col)
        uv_atlas(walls)
        diffuse = new_image(f"{name}_diffuse", a.res, fill)
        normal = new_image(f"{name}_normal", a.res, (0.5, 0.5, 1.0, 1.0), non_color=True) if a.normal else None
        mat, tex, ntex = bake_material(walls, name, diffuse, normal)
        nodes = mat.node_tree.nodes
        nodes.active = tex
        log(f"{name}: {len(picked)} hoonet, küpsetan värvi ({a.res}px)")
        do_bake("EMIT", [src], walls, a.cage, margin_px=max(4, a.res // 256))
        if normal is not None:
            nodes.active = ntex
            log(f"{name}: küpsetan normal map'i")
            do_bake("NORMAL", [src], walls, a.cage, margin_px=max(4, a.res // 256))
        for img in filter(None, (diffuse, normal)):
            img.filepath_raw = str(a.textures / f"{img.name}.png")
            img.file_format = "PNG"
            img.save()
            log(f"  -> {img.filepath_raw}")
        for b in picked:
            b.hide_set(True)
            b.hide_render = True
        if roofs is not None:
            log(f"  katused: {roofs.name}")

    if lc:
        lc.hide_viewport = True
    if a.save:
        save(a.save)


if __name__ == "__main__":
    main(script_args())
