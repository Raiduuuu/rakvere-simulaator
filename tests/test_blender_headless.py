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


def _track_fixture(d: Path) -> Path:
    """DTM 1 m võrk (> 65 535 tipu), sirge 7 m tee x-telje suunas 0,3 m maapinnast allpool, keskjoon."""
    out = d / "out"
    out.mkdir(parents=True)
    n = 262
    with open(out / "dtm_local.obj", "w") as f:
        f.write("o MaRu_DTM\n")
        for j in range(n):
            for i in range(n):
                f.write(f"v {i - 131} {j - 131} 1.0\n")
        for j in range(n):
            for i in range(n):
                f.write(f"vt {i / (n - 1)} {j / (n - 1)}\n")
        for j in range(n - 1):
            for i in range(n - 1):
                a = j * n + i + 1
                f.write(f"f {a}/{a} {a + 1}/{a + 1} {a + n + 1}/{a + n + 1} {a + n}/{a + n}\n")
    (out / "teelint_local.mtl").write_text("newmtl asfalt\nKd 0.5 0.5 0.5\n")
    (out / "teelint_local.obj").write_text(
        "mtllib teelint_local.mtl\no 1ROAD_000\nusemtl asfalt\n"
        "v -100 -3.5 0.7\nv 100 -3.5 0.7\nv 100 3.5 0.7\nv -100 3.5 0.7\n"
        "vt 0 0\nvt 50 0\nvt 50 2\nvt 0 2\nf 1/1 2/2 3/3 4/4\n")
    with open(out / "teelint_keskjoon.csv", "w") as f:
        f.write("s_m,x,y,z_raw,z,grade_pct,width_m,surface,street\n")
        for k in range(201):
            f.write(f"{k},{k - 100},0,0.7,0.7,0,7,ASPHALT,Test\n")
    return out


def test_track_export_split(tmp_path):
    import build_scene
    import export_ac
    import track_ac

    out = _track_fixture(tmp_path)
    res = tmp_path / "res"
    blend = res / "rakvere.blend"
    bpy.ops.wm.read_homefile(use_empty=True)
    build_scene.main(["--out", str(out), "--save", str(blend)])
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    track_ac.main(["--out", str(out), "--textures", str(res / "tex"), "--save", str(blend), "--tex-res", "128"])
    bpy.ops.wm.open_mainfile(filepath=str(blend))

    assert (res / "tex" / "rada_asfalt_diffuse.png").exists()
    assert (res / "tex" / "rada_asfalt_normal.png").exists()
    mat = bpy.data.materials["asfalt"]
    assert any(nd.type == "TEX_IMAGE" for nd in mat.node_tree.nodes)

    dtm = bpy.data.objects["1GRASS_maastik"]
    z = {(round(v.co.x), round(v.co.y)): v.co.z for v in dtm.data.vertices}
    assert abs(z[(0, 0)] - 0.45) < 1e-3          # tee all: 0,7 - 0,25
    assert abs(z[(0, 4)] - 0.65) < 1e-3          # serva üleminek: 0,45 + 0,4 * 0,5
    assert abs(z[(0, 20)] - 1.0) < 1e-6           # kaugel puutumata

    start = bpy.data.objects["AC_START_0"]
    assert abs(start.location.x + 100) < 1e-3 and start.matrix_world.col[1].x > 0.99  # Y sõidusuunas (+X)
    for name in ("AC_PIT_0", "AC_HOTLAP_START_0", "AC_TIME_0_L", "AC_TIME_0_R"):
        assert name in bpy.data.objects
    assert bpy.data.objects["AC_TIME_0_L"].location.y > 3 > -3 > bpy.data.objects["AC_TIME_0_R"].location.y

    n_obj = len(bpy.data.objects)
    export_ac.main(["--out", str(res / "ac")])
    assert len(bpy.data.objects) == n_obj  # ajutised tükid kustutatud
    rep = (res / "ac" / "kontroll.txt").read_text(encoding="utf-8")
    assert "LIIGA SUUR" not in rep and "PUUDUB" not in rep, rep
    assert (res / "ac" / "data" / "surfaces.ini").exists()
    assert (res / "ac" / "MaRu.fbx").stat().st_size > 100_000


def test_city_dress_trees_walls_ui(tmp_path):
    import build_scene
    import dress_city
    import export_ac
    import track_ac

    _fixture(tmp_path)  # LOD2 hooned bldg_1 (0..10, 0..8) ja bldg_far, tee y -5..-2
    out = tmp_path / "out"
    # DTM 40 x 30 m koos ortofotoga (punane pilt)
    bpy.ops.wm.read_homefile(use_empty=True)
    img = bpy.data.images.new("orto", 16, 16)
    img.pixels.foreach_set(np.tile([1.0, 0.0, 0.0, 1.0], 256).astype(np.float32))
    img.filepath_raw = str(out / "orto_clip.png")
    img.file_format = "PNG"
    img.save()
    lines = ["mtllib dtm_local.mtl", "o MaRu_DTM", "usemtl MaRu_Ortofoto"]
    nx, ny = 41, 31
    lines += [f"v {i - 20} {j - 15} -0.2" for j in range(ny) for i in range(nx)]
    lines += [f"vt {i / (nx - 1)} {j / (ny - 1)}" for j in range(ny) for i in range(nx)]
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i + 1
            q = (a, a + 1, a + nx + 1, a + nx)
            lines.append("f " + " ".join(f"{k}/{k}" for k in q))
    (out / "dtm_local.obj").write_text("\n".join(lines) + "\n")
    (out / "dtm_local.mtl").write_text("newmtl MaRu_Ortofoto\nKd 1 1 1\nmap_Kd orto_clip.png\n")
    (out / "trees_local.csv").write_text("x,y,z,h,r\n-15,10,0,10,3\n5,-3.5,0,8,2\n5,4,0,8,2\n")
    with open(out / "teelint_keskjoon.csv", "w") as f:
        f.write("s_m,x,y,z_raw,z,grade_pct,width_m,surface,street\n")
        pts = [(-5 + t, -3.5) for t in range(21)] + [(15, -3.5 + t) for t in range(1, 21)]
        pts += [(15 - t, 16.5) for t in range(1, 21)] + [(-5, 16.5 - t) for t in range(1, 20)]
        for k, (x, y) in enumerate(pts):
            f.write(f"{k},{x},{y},0,0,0,3,ASPHALT,T\n")

    res = tmp_path / "res"
    blend = res / "rakvere.blend"
    build_scene.main(["--out", str(out), "--save", str(blend)])
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    track_ac.main(["--out", str(out), "--textures", str(res / "tex"), "--save", str(blend), "--tex-res", "64",
                   "--ac-dir", str(res / "ac")])
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    dress_city.main(["--out", str(out), "--textures", str(res / "tex"), "--save", str(blend), "--tex-res", "128"])
    bpy.ops.wm.open_mainfile(filepath=str(blend))

    b = bpy.data.objects["bldg_1"]
    mats = [s.material.name for s in b.material_slots]
    assert mats[0].startswith("fassaad_") and mats[1] == "katus_orto"
    roof = [p for p in b.data.polygons if p.material_index == 1]
    assert len(roof) == 1  # LOD2_Katus
    uv = b.data.uv_layers.active.data
    u, v = uv[roof[0].loop_start].uv  # katuse nurk (0, 0) -> DTM UV (20/40, 15/30)
    assert abs(u - 0.5) < 0.01 and abs(v - 0.5) < 0.01, (u, v)
    assert (res / "tex" / "fassaad_0_diffuse.png").exists()

    trees = bpy.data.objects["puud"]
    # 3 puud: üks tee peal ja üks hoones jäetakse välja
    n_crowns = sum(1 for p in trees.data.polygons if p.material_index == 1)
    assert n_crowns == 80, n_crowns

    walls = [o.name for o in bpy.data.collections["Seinad"].objects]
    assert walls and all(w.startswith("1WALL_") for w in walls)
    for name in ("AC_START_0", "AC_START_3", "AC_PIT_3", "AC_HOTLAP_START_0"):
        assert name in bpy.data.objects
    ui = (res / "ac" / "ui" / "ui_track.json").read_text(encoding="utf-8")
    assert '"length": "80"' in ui and '"run": "counter-clockwise"' in ui, ui
    assert (res / "ac" / "map.png").exists() and "X_OFFSET" in (res / "ac" / "data" / "map.ini").read_text()

    export_ac.main(["--out", str(res / "ac")])
    rep = (res / "ac" / "kontroll.txt").read_text(encoding="utf-8")
    assert "Puud" in rep and "Seinad" in rep, rep
