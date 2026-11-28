"""Impordi torustiku väljund Blenderisse (Blender 4.x).

Kasutus:
  * Scripting sakk -> ava see fail -> Run Script, VÕI
  * käsurealt:  blender --python blender/import_rakvere.py -- C:/tee/rakvere-simulaator/out
  * teisest skriptist: ``import import_rakvere; import_rakvere.main(Path(...))``
    (nii teeb blender/headless/build_scene.py pilves)

Skript EI lähtesta Blenderit (read_factory_settings lõhuks kasutajaliidese ja
katkestaks skripti). Selle asemel tühjendab ta ainult enda kollektsioonid
"MaRu" ja "Rada" ning impordib failid uuesti. Muu stseen jääb puutumata.

Kõik OBJ failid on juba Z-üles lokaalsetes meetrites, seega impordime
identiteetteisendusega: forward_axis='Y', up_axis='Z'.
"""
import os
import sys
from pathlib import Path

import bpy

# --- kaust ---------------------------------------------------------------
def _out_dir() -> Path:
    if "--" in sys.argv:
        args = sys.argv[sys.argv.index("--") + 1:]
        if args:
            return Path(args[0])
    if os.environ.get("RAKVERE_OUT"):
        return Path(os.environ["RAKVERE_OUT"])
    # skript asub <repo>/blender/, väljund <repo>/out/
    here = Path(bpy.path.abspath("//")) if bpy.data.filepath else None
    for base in filter(None, [Path(__file__).resolve().parent.parent if "__file__" in globals() else None, here]):
        cand = base / "out"
        if cand.is_dir():
            return cand
    raise RuntimeError("Ei leia out/ kausta. Anna tee: blender --python import_rakvere.py -- <out kaust>")


LAYERS = {
    "MaRu": [
        ("dtm_local.obj", "obj"),
        ("lod2_hooned_local.obj", "obj"),
        ("lidar_ground_local.ply", "ply"),
    ],
    "Rada": [
        ("teelint_local.obj", "obj"),
    ],
}


# --- abifunktsioonid -------------------------------------------------------
def fresh_collection(name: str) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    for obj in list(col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    return col


def import_into(col: bpy.types.Collection, path: Path, kind: str) -> int:
    before = set(bpy.data.objects)
    if kind == "obj":
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    else:
        bpy.ops.wm.ply_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
    return len(new)


def main(out_dir: Path | None = None) -> None:
    OUT_DIR = Path(out_dir) if out_dir else _out_dir()
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    for col_name, files in LAYERS.items():
        col = fresh_collection(col_name)
        for fname, kind in files:
            p = OUT_DIR / fname
            if p.exists():
                n = import_into(col, p, kind)
                print(f"[Rakvere] {fname}: {n} objekti -> {col_name}")
            else:
                print(f"[Rakvere] puudub: {fname}")
        # LOD2 OBJ (kui CityGML-i polnud) võib olla mitu faili
        if col_name == "MaRu":
            for p in sorted(OUT_DIR.glob("lod2_*_local.obj")):
                if p.name != "lod2_hooned_local.obj":
                    import_into(col, p, "obj")

    # vaate kärpimiskaugus ~2 km linna jaoks
    if bpy.context.screen:
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.clip_start = 0.1
                        space.clip_end = 5000.0
    print(f"[Rakvere] Valmis. Allikas: {OUT_DIR}")


if __name__ == "__main__":
    main()
