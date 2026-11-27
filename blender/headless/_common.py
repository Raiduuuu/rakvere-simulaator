"""Ühised abifunktsioonid headless-skriptidele (blender -b ... -P <skript> -- <argumendid>)."""
from __future__ import annotations

import sys
from pathlib import Path

import bpy


def script_args() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def log(msg: str) -> None:
    print(f"[Rakvere] {msg}", flush=True)


def enable_gpu() -> str:
    """Cycles GPU (OptiX > CUDA), muidu CPU. Tagastab kasutatud seadme."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        scene.cycles.device = "CPU"
        return "CPU"
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            return f"{kind}: " + ", ".join(d.name for d in gpus)
    scene.cycles.device = "CPU"
    return "CPU"


def get_collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(col)
    return col


def mesh_objects(col_name: str) -> list[bpy.types.Object]:
    col = bpy.data.collections.get(col_name)
    if col is None:
        return []
    return [o for o in col.all_objects if o.type == "MESH"]


def world_bbox(objs) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    from mathutils import Vector

    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    for o in objs:
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            for i in range(3):
                lo[i] = min(lo[i], w[i])
                hi[i] = max(hi[i], w[i])
    return tuple(lo), tuple(hi)


def bbox_overlap(a, b, margin: float = 0.0) -> float:
    """Kasti a ja (margin võrra laiendatud) kasti b ühisosa pindala plaanis (0 = ei kattu)."""
    (alo, ahi), (blo, bhi) = a, b
    area = 1.0
    for i in range(2):
        d = min(ahi[i], bhi[i] + margin) - max(alo[i], blo[i] - margin)
        if d <= 0:
            return 0.0
        area *= d
    return area


def save(path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    try:
        bpy.ops.file.make_paths_relative()
        bpy.ops.wm.save_mainfile(compress=True)
    except RuntimeError:
        pass
    log(f"salvestatud {path}")
