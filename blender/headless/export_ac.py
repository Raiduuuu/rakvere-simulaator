"""Ekspordi kollektsioonid FBX-iks Assetto Corsa jaoks (ksEditor / FTE teevad edasi KN5).

    blender -b rakvere.blend -P blender/headless/export_ac.py -- --collections Rada,MaRu,Fassaadid,Hero,AC --out <kaust>

* Iga kollektsioon eraldi failina <kaust>/<kollektsioon>.fbx + kõik koos rakvere.fbx.
* Teljed: Blender Z-üles -> FBX Y-üles (-Z ette), meetrid. Tekstuurid kopeeritakse kõrvale.
* Liiga suured meshid (KN5: <= 65535 tippu objekti kohta, nt DTM) tükeldatakse ekspordiks
  --tile meetrised ruudud (nimi_XX_YY, prefiks nagu 1GRASS_ jääb alles); .blend jääb puutumata.
* Tühjad objektid (AC_START_0, AC_TIME_0_L ...) lähevad kaasa.
* data/surfaces.ini (config/ac/) kopeeritakse kõrvale.
* kontroll.txt: AC piirangud (sõidetavate pindade nimed 1ROAD_ jne).
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from _common import log, script_args  # noqa: E402

AC_MAX_VERTS = 65535
SURFACE_RE = re.compile(r"^\d+(ROAD|SETT|KERB|SIDEWALK|GRASS|SAND|GRAVEL)", re.I)


def too_big(o) -> bool:
    me = o.data
    return len(me.vertices) > AC_MAX_VERTS or len(me.loops) > AC_MAX_VERTS * 1.5


def split_grid(o, tile: float) -> list:
    """Tükelda mesh plaanis tile x tile ruutudeks (maailmakoordinaadid, UV ja materjalid säilivad)."""
    me = o.data
    mw = np.array(o.matrix_world)
    nv, nl, npoly = len(me.vertices), len(me.loops), len(me.polygons)
    co = np.empty(nv * 3); me.vertices.foreach_get("co", co)
    co = co.reshape(nv, 3) @ mw[:3, :3].T + mw[:3, 3]
    lv = np.empty(nl, dtype=np.int64); me.loops.foreach_get("vertex_index", lv)
    ls = np.empty(npoly, dtype=np.int64); me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(npoly, dtype=np.int64); me.polygons.foreach_get("loop_total", lt)
    mi = np.empty(npoly, dtype=np.int64); me.polygons.foreach_get("material_index", mi)
    cen = np.empty(npoly * 3); me.polygons.foreach_get("center", cen)
    cen = cen.reshape(npoly, 3) @ mw[:3, :3].T + mw[:3, 3]
    uvs = []
    for layer in me.uv_layers:
        a = np.empty(nl * 2); layer.data.foreach_get("uv", a)
        uvs.append((layer.name, a.reshape(nl, 2)))
    key = np.floor(cen[:, :2] / tile).astype(np.int64)
    kmin = key.min(0)
    parts = []
    for kx, ky in sorted({(int(a), int(b)) for a, b in key}):
        pidx = np.where((key[:, 0] == kx) & (key[:, 1] == ky))[0]
        loops = np.concatenate([np.arange(ls[p], ls[p] + lt[p]) for p in pidx])
        verts, remap = np.unique(lv[loops], return_inverse=True)
        new = bpy.data.meshes.new(f"{o.name}_{kx - kmin[0]:02d}_{ky - kmin[1]:02d}")
        new.vertices.add(len(verts)); new.vertices.foreach_set("co", co[verts].ravel())
        new.loops.add(len(loops)); new.loops.foreach_set("vertex_index", remap.astype(np.int32))
        new.polygons.add(len(pidx))
        new.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(lt[pidx])[:-1]]).astype(np.int32))
        new.polygons.foreach_set("material_index", mi[pidx].astype(np.int32))
        for name, a in uvs:
            new.uv_layers.new(name=name).data.foreach_set("uv", a[loops].ravel())
        for m in me.materials:
            new.materials.append(m)
        new.update(calc_edges=True)
        ob = bpy.data.objects.new(new.name, new)
        bpy.context.scene.collection.objects.link(ob)
        parts.append(ob)
    return parts


def gather(col_name: str, tile: float) -> tuple[list, list]:
    """(ekspordiobjektid, ajutised tükid) kollektsioonist: nähtavad meshid + tühjad objektid."""
    col = bpy.data.collections.get(col_name)
    if col is None:
        return [], []
    objs, temp = [], []
    for o in col.all_objects:
        if o.hide_render:
            continue
        if o.type == "EMPTY":
            objs.append(o)
        elif o.type == "MESH" and len(o.data.polygons) > 0:
            if too_big(o):
                parts = split_grid(o, tile)
                log(f"{o.name}: {len(o.data.vertices)} tippu -> {len(parts)} tükki ({tile:.0f} m)")
                objs += parts
                temp += parts
            else:
                objs.append(o)
    return objs, temp


def export(objs, path: Path) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.fbx(
        filepath=str(path), use_selection=True, object_types={"MESH", "EMPTY"},
        apply_unit_scale=True, apply_scale_options="FBX_SCALE_NONE", global_scale=1.0,
        axis_forward="-Z", axis_up="Y", use_mesh_modifiers=True, mesh_smooth_type="FACE",
        add_leaf_bones=False, path_mode="COPY", embed_textures=False,
    )
    log(f"{path.name}: {len(objs)} objekti")


def check(objs, col_name: str) -> list[str]:
    notes = []
    for o in objs:
        if o.type != "MESH":
            continue
        me = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        # KN5 jagab tipu iga UV/normaali õmbluse kohal -> hinnang kolmnurkade nurkade arvu järgi
        corners = len(me.loops)
        verts = len(me.vertices)
        o.to_mesh_clear()
        if verts > AC_MAX_VERTS or corners > AC_MAX_VERTS * 1.5:
            notes.append(f"LIIGA SUUR  {col_name}/{o.name}: {verts} tippu, {corners} nurka -> jaga tükkideks")
        if col_name == "Rada" and not SURFACE_RE.match(o.name):
            notes.append(f"NIMI        Rada/{o.name}: sõidetav pind peab algama nt 1ROAD_ / 1SETT_")
        if not o.material_slots or not any(s.material for s in o.material_slots):
            notes.append(f"MATERJAL    {col_name}/{o.name}: materjal puudub")
    return notes


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="export_ac.py")
    ap.add_argument("--collections", default="Rada,MaRu,Puud,Seinad,Margid,Inventar,Fassaadid,Hero,AC")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tile", type=float, default=100.0, help="suurte meshide tükelduse ruut (m)")
    ap.add_argument("--surfaces", type=Path, default=HERE.parent.parent / "config" / "ac" / "surfaces.ini")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    allobjs, notes, temp = [], [], []
    for name in [c.strip() for c in a.collections.split(",") if c.strip()]:
        objs, t = gather(name, a.tile)
        temp += t
        if not objs:
            log(f"{name}: tühi või puudub, jätan vahele")
            continue
        notes += check(objs, name)
        export(objs, a.out / f"{name}.fbx")
        allobjs += objs
    if not allobjs:
        raise SystemExit("Midagi pole eksportida")
    export(allobjs, a.out / "rakvere.fbx")
    cols = sorted({c.name for o in allobjs for c in o.users_collection if c.name != "Scene Collection"})
    report = [f"AC eksport: {', '.join(cols)}; {sum(o.type == 'MESH' for o in allobjs)} meshi"]
    empties = sorted(o.name for o in allobjs if o.type == "EMPTY")
    for req in ("AC_START_0", "AC_PIT_0", "AC_TIME_0_L", "AC_TIME_0_R"):
        if req not in empties:
            notes.append(f"PUUDUB      {req} (tühi objekt, Y-telg sõidusuunas)")
    report += notes or ["Probleeme ei leitud."]
    if a.surfaces.exists():
        (a.out / "data").mkdir(exist_ok=True)
        shutil.copy(a.surfaces, a.out / "data" / "surfaces.ini")
        report.append("data/surfaces.ini: lisapinnad SETT, SIDEWALK")
    report.append("Järgmine samm: ksEditor -> rakvere.fbx -> shaderid (ksPerPixel / ksPerPixelNM) -> KN5 "
                  "content/tracks/rakvere/rakvere.kn5; data/ kaust sinna kõrvale. Kontrolli AC_START_0 suunda.")
    for o in temp:
        me = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.meshes.remove(me)
    (a.out / "kontroll.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    for line in report:
        log(line)


if __name__ == "__main__":
    main(script_args())
