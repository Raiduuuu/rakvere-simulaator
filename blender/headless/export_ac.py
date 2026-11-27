"""Ekspordi kollektsioonid FBX-iks Assetto Corsa jaoks (ksEditor / FTE teevad edasi KN5).

    blender -b rakvere.blend -P blender/headless/export_ac.py -- --collections Rada,Fassaadid,Hero --out <kaust>

* Iga kollektsioon eraldi failina <kaust>/<kollektsioon>.fbx + kõik koos rakvere.fbx.
* Teljed: Blender Z-üles -> FBX Y-üles (-Z ette), meetrid. Tekstuurid kopeeritakse kõrvale.
* kontroll.txt: AC piirangud (KN5 mesh <= 65535 tippu, sõidetavate pindade nimed 1ROAD_ jne).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bpy  # noqa: E402

from _common import log, mesh_objects, script_args  # noqa: E402

AC_MAX_VERTS = 65535
SURFACE_RE = re.compile(r"^\d+(ROAD|SETT|KERB|SIDEWALK|GRASS|SAND|GRAVEL)", re.I)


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
    ap.add_argument("--collections", default="Rada,Fassaadid,Hero")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    allobjs, notes = [], []
    for name in [c.strip() for c in a.collections.split(",") if c.strip()]:
        objs = [o for o in mesh_objects(name) if not o.hide_render]
        if not objs:
            log(f"{name}: tühi või puudub, jätan vahele")
            continue
        notes += check(objs, name)
        export(objs, a.out / f"{name}.fbx")
        allobjs += objs
    if not allobjs:
        raise SystemExit("Midagi pole eksportida")
    export(allobjs, a.out / "rakvere.fbx")
    report = ["AC eksport: " + ", ".join(sorted({c.name for o in allobjs for c in o.users_collection}))]
    report += notes or ["Probleeme ei leitud."]
    report.append("Järgmine samm: ksEditor/FTE -> KN5, lisa AC_START_0, AC_PIT_0, AC_TIME_0_L/R tühjad objektid.")
    (a.out / "kontroll.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    for line in report:
        log(line)


if __name__ == "__main__":
    main(script_args())
