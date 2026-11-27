"""Headless Blenderi skriptid (build -> bake -> export). Vajab `pip install bpy`, muidu jäetakse vahele."""
import sys
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "blender" / "headless"))


def _fixture(d: Path) -> None:
    out, hero = d / "out", d / "hero" / "test"
    out.mkdir(parents=True)
    hero.mkdir(parents=True)
    v = [(0, 0, 0), (10, 0, 0), (10, 8, 0), (0, 8, 0), (0, 0, 9), (10, 0, 9), (10, 8, 9), (0, 8, 9)]
    lines = ["mtllib lod2_hooned_local.mtl", "o bldg_1"] + [f"v {a} {b} {c}" for a, b, c in v]
    lines += ["usemtl LOD2_Sein", "f 1 2 6 5", "f 2 3 7 6", "f 3 4 8 7", "f 4 1 5 8",
              "usemtl LOD2_Katus", "f 5 6 7 8", "usemtl LOD2_Pohi", "f 1 4 3 2"]
    lines += ["o bldg_far"] + [f"v {a + 100} {b} {c}" for a, b, c in v]
    lines += ["usemtl LOD2_Sein", "f 9 10 14 13", "f 10 11 15 14", "f 11 12 16 15", "f 12 9 13 16"]
    (out / "lod2_hooned_local.obj").write_text("\n".join(lines) + "\n")
    (out / "lod2_hooned_local.mtl").write_text("newmtl LOD2_Sein\nnewmtl LOD2_Katus\nnewmtl LOD2_Pohi\n")
    (out / "teelint_local.obj").write_text("o 1ROAD_000\nv -5 -5 0\nv 15 -5 0\nv 15 -2 0\nv -5 -2 0\nf 1 2 3 4\n")
    # "2DGS mesh": punased/sinised triibud 10 cm esiseina ees
    nx, nz = 41, 37
    verts = [(x, -0.1, z) for z in np.linspace(0, 9, nz) for x in np.linspace(0, 10, nx)]
    cols = [(255, 0, 0) if int(x) % 2 == 0 else (0, 0, 255) for x, _, _ in verts]
    faces = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(nz - 1) for i in range(nx - 1)]
    with open(hero / "test_2dgs.ply", "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
                f"property uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(faces)}\n"
                "property list uchar int vertex_indices\nend_header\n")
        for (x, y, z), (r, g, b) in zip(verts, cols):
            f.write(f"{x} {y} {z} {r} {g} {b}\n")
        for q in faces:
            f.write("4 " + " ".join(map(str, q)) + "\n")


def test_build_bake_export(tmp_path):
    import bake_facades
    import build_scene
    import export_ac

    _fixture(tmp_path)
    res = tmp_path / "res"
    blend = res / "rakvere.blend"
    bpy.ops.wm.read_homefile(use_empty=True)
    build_scene.main(["--out", str(tmp_path / "out"), "--hero", str(tmp_path / "hero"), "--save", str(blend)])
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    assert [o.name for o in bpy.data.collections["HeroHigh"].objects] == ["test_2dgs"]

    bake_facades.main(["--res", "128", "--samples", "1", "--textures", str(res / "tex"), "--save", str(blend)])
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    names = {o.name for o in bpy.data.collections["Fassaadid"].objects}
    assert names == {"FASSAAD_test", "KATUS_test"}  # kauge hoone jäi puutumata
    assert bpy.data.objects["bldg_1"].hide_render and not bpy.data.objects["bldg_far"].hide_render

    img = bpy.data.images.load(str(res / "tex" / "test_diffuse.png"))
    px = np.array(img.pixels[:]).reshape(-1, 4)
    red = ((px[:, 0] > 0.6) & (px[:, 2] < 0.3)).sum()
    blue = ((px[:, 2] > 0.6) & (px[:, 0] < 0.3)).sum()
    assert red > 500 and blue > 500, (red, blue)

    export_ac.main(["--out", str(res / "ac")])
    assert (res / "ac" / "rakvere.fbx").stat().st_size > 1000
    assert (res / "ac" / "Fassaadid.fbx").exists()
    assert "Fassaadid" in (res / "ac" / "kontroll.txt").read_text(encoding="utf-8")
