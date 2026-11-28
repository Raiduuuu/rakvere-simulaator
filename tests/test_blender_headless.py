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

    b = bpy.data.objects["bldg_1"]  # 9 m, lame katus -> krohvitud kivimaja
    mats = [s.material.name for s in b.material_slots]
    assert mats[0].startswith("fassaad_krohv_") and mats[0].endswith("_all"), mats
    assert mats[1].endswith("_yla") and mats[2].startswith("katus_bituumen_"), mats  # lame katus
    idx = [p.material_index for p in b.data.polygons]
    assert idx.count(2) == 1  # LOD2_Katus
    # 3/4 = sama fassaad ilma akendeta (külg- ja tagaseinad); tänava poole jääv sein on aknaga
    assert mats[3] == mats[0] + "_pime" and mats[4] == mats[1] + "_pime", mats
    ground = sum(idx.count(i) for i in (0, 3))
    upper = sum(idx.count(i) for i in (1, 4))
    assert ground >= 4 and upper >= 4, idx  # seinad lõigatud 3,2 m kõrgusel
    assert idx.count(1) >= 1 and idx.count(4) >= 1, idx  # nii aknaga kui pimedaid seinu
    for p in b.data.polygons:
        zc = sum((b.matrix_world @ b.data.vertices[i].co).z for i in p.vertices) / len(p.vertices)
        if p.material_index in (1, 4):
            assert zc > 3.2
        elif p.material_index in (0, 3) and abs(p.normal.z) < 0.5:
            assert zc < 3.2
    roof = next(p for p in b.data.polygons if p.material_index == 2)
    uv = b.data.uv_layers.active.data
    for li in range(roof.loop_start, roof.loop_start + roof.loop_total):  # lame katus: UV = (x, y) / 4 m
        w = b.matrix_world @ b.data.vertices[b.data.loops[li].vertex_index].co
        u, v = uv[li].uv
        assert abs(u - w.x / dress_city.ROOF_TILE_M) < 1e-3 and abs(v - w.y / dress_city.ROOF_TILE_M) < 1e-3
    others = [o for o in bpy.data.objects if o.name.startswith("bldg_") and o.name != "bldg_1"]
    sloped = [o.material_slots[2].material.name for o in others if len(o.material_slots) > 2]
    assert sloped and all(n.startswith("katus_") and "bituumen" not in n for n in sloped), sloped
    for name in ("fassaad_krohv_0_all", "fassaad_krohv_0_yla", "fassaad_puit_0_all", "fassaad_paneel_1_yla",
                 "fassaad_kirik_0_yla", "fassaad_krohv_0_yla_pime",
                 "katus_kivi_0", "katus_plekk_1", "katus_eterniit_0", "katus_bituumen_0"):
        assert (res / "tex" / f"{name}_diffuse.png").exists(), name

    trees = bpy.data.objects["puud"]
    # 3 puud: üks tee peal ja üks hoones jäetakse välja
    n_crowns = sum(1 for p in trees.data.polygons if p.material_index == 1)
    assert n_crowns in (80 + 2 * 20, 80 + 3 * 20, 80 + 4 * 20), n_crowns  # põhikobar + 2-4 väikest (r = 3 m)

    walls = [o.name for o in bpy.data.collections["Seinad"].objects]
    assert walls and all(w.startswith("1WALL_") for w in walls)
    # seina esikülg (normaal) tee poole, muidu AC laseb autol läbi sõita
    cl = np.array([(-5 + t, -3.5) for t in range(21)] + [(15, -3.5 + t) for t in range(1, 21)]
                  + [(15 - t, 16.5) for t in range(1, 21)] + [(-5, 16.5 - t) for t in range(1, 20)], float)
    good = []
    for o in bpy.data.collections["Seinad"].objects:
        for p in o.data.polygons:
            if p.area < 1e-6:  # sisekurvi silmuse asemel kokku surutud tahk
                continue
            c = np.array((o.matrix_world @ p.center)[:2])
            q = cl[np.argmin(np.linalg.norm(cl - c, axis=1))]
            n = np.array((o.matrix_world.to_3x3() @ p.normal)[:2])
            good.append(np.dot(n, q - c) > 0)
    print("seina tahke tee poole:", sum(good), "/", len(good))
    assert np.mean(good) > 0.97  # sisekurvi silmused lõigatakse ära (geom2d.untangle)
    for name in ("AC_START_0", "AC_START_3", "AC_PIT_3", "AC_HOTLAP_START_0"):
        assert name in bpy.data.objects
    ui = (res / "ac" / "ui" / "ui_track.json").read_text(encoding="utf-8")
    assert '"length": "80"' in ui and '"run": "counter-clockwise"' in ui, ui
    assert (res / "ac" / "map.png").exists() and "X_OFFSET" in (res / "ac" / "data" / "map.ini").read_text()

    export_ac.main(["--out", str(res / "ac")])
    rep = (res / "ac" / "kontroll.txt").read_text(encoding="utf-8")
    assert "Puud" in rep and "Seinad" in rep, rep


def test_street_markings_inventory(tmp_path):
    import json

    import build_scene
    import export_ac
    import street_ac
    import track_ac

    out = _track_fixture(tmp_path)  # sirge 7 m asfalt x = -100..100, tee z = 0,7
    osm = {"points": [
        {"x": 20.0, "y": 0.5, "kind": "crossing", "tags": {"highway": "crossing"}},
        {"x": 50.0, "y": 6.0, "kind": "sign", "tags": {"traffic_sign": "maxspeed", "maxspeed": "30"}},
        {"x": 60.0, "y": 8.0, "kind": "bench", "tags": {"amenity": "bench"}},
        {"x": 0.0, "y": 0.2, "kind": "signals", "tags": {"highway": "traffic_signals"}},
        {"x": 10.0, "y": 90.0, "kind": "bench", "tags": {"amenity": "bench"}},  # liiga kaugel
    ], "lines": [{"xy": [[-50, 10], [-40, 10]], "kind": "fence", "tags": {"barrier": "fence"}}]}
    (out / "osm_objektid_local.json").write_text(json.dumps(osm))
    res = tmp_path / "res"
    blend = res / "rakvere.blend"
    bpy.ops.wm.read_homefile(use_empty=True)
    build_scene.main(["--out", str(out), "--save", str(blend)])
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    track_ac.main(["--out", str(out), "--textures", str(res / "tex"), "--save", str(blend), "--tex-res", "64"])
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    street_ac.main(["--out", str(out), "--textures", str(res / "tex"), "--save", str(blend)])
    bpy.ops.wm.open_mainfile(filepath=str(blend))

    m = bpy.data.objects["margistus"]
    co = np.array([v.co[:] for v in m.data.vertices])
    assert np.allclose(co[:, 2], 0.7 + street_ac.PAINT_LIFT, atol=1e-3)  # värv teel, 1,2 cm kõrgemal
    dash = co[np.abs(co[:, 1]) < 0.1]
    assert len(dash) > 40  # keskjoone kriipsud
    zeb = co[(np.abs(co[:, 0] - 20) < 1.6) & (np.abs(co[:, 1]) > 1.0)]
    assert zeb[:, 1].max() > 2.5 and zeb[:, 1].min() < -2.5  # sebra üle kogu tee
    assert (np.abs(co[:, 0] + 100) < 1.1).sum() >= 14  # kabemustriga start-finiš

    inv = bpy.data.objects["inventar"]
    mats = {s.material.name for s in inv.material_slots}
    assert {"metall_hall", "lamp_klaas", "margid", "pink_puit", "aed_puit", "foor_punane"} <= mats, mats
    co = np.array([inv.matrix_world @ v.co for v in inv.data.vertices])
    assert co[:, 2].max() > 8.0  # valgustid 8 m
    assert co[:, 1].max() < 12   # kauge pink jäi välja
    assert (res / "tex" / "margid_atlas_diffuse.png").exists()

    export_ac.main(["--out", str(res / "ac")])
    rep = (res / "ac" / "kontroll.txt").read_text(encoding="utf-8")
    assert "Margid" in rep and "Inventar" in rep, rep


def test_sign_atlas_and_kinds():
    import street_ac

    img = street_ac.sign_atlas(64)
    assert img.shape == (128, 256, 3)
    assert street_ac.sign_kind({"traffic_sign": "maxspeed", "maxspeed": "30"}, "sign") == "speed30"
    assert street_ac.sign_kind({}, "give_way") == "give_way"
    assert street_ac.sign_kind({"traffic_sign": "EE:123"}, "sign") == "generic"
    u0, v0, du, dv = street_ac.sign_cell("stop")
    assert (u0, v0, du, dv) == (0.25, 0.5, 0.25, 0.5)


def _read_kn5(path: Path):
    """Minimaalne KN5 v5 lugeja: (tekstuurid, materjalid, sõlmed); kontrollib, et fail loeti lõpuni."""
    import struct

    b = path.read_bytes()
    p = [6]

    def r(fmt):
        v = struct.unpack_from(fmt, b, p[0])
        p[0] += struct.calcsize(fmt)
        return v if len(v) > 1 else v[0]

    def s():
        n = r("I")
        p[0] += n
        return b[p[0] - n:p[0]].decode()

    assert b[:6] == b"sc6969" and r("I") == 5
    tex = {}
    for _ in range(r("i")):
        r("i")
        name = s()
        n = r("I")
        tex[name] = b[p[0]:p[0] + n]
        p[0] += n
    mats = []
    for _ in range(r("i")):
        m = {"name": s(), "shader": s(), "props": {}, "tex": {}}
        r("B"), r("?"), r("i")
        for _ in range(r("I")):
            pn = s()
            a = r("f"); r("2f"); c = r("3f"); r("4f")
            m["props"][pn] = (a, c)
        for _ in range(r("I")):
            slot = s(); r("I"); m["tex"][slot] = s()
        mats.append(m)
    nodes = []

    def node():
        cls, name, nch, _ = r("I"), s(), r("I"), r("?")
        d = {"cls": cls, "name": name}
        if cls == 1:
            d["m"] = r("16f")
        else:
            d["cast"], d["vis"], d["transp"] = r("?"), r("?"), r("?")
            nv = r("I")
            v = np.frombuffer(b, np.float32, nv * 11, p[0]).reshape(nv, 11)
            p[0] += nv * 44
            ni = r("I")
            idx = np.frombuffer(b, np.uint16, ni, p[0])
            p[0] += ni * 2
            d.update(pos=v[:, :3], nrm=v[:, 3:6], tan=v[:, 8:11], nv=nv, maxidx=int(idx.max()) if ni else -1, mat=r("I"))
            r("I"), r("2f"), r("3f"), r("f")
            d["rend"] = r("?")
        nodes.append(d)
        for _ in range(nch):
            node()

    node()
    assert p[0] == len(b)
    return tex, mats, nodes


def test_kn5_modules(tmp_path):
    """Rada -> KN5 moodulid + models.ini (vajab RK_KN5_ADDON = blender-assetto-corsa-tools kaust)."""
    import os

    import build_scene
    import kn5_ac
    import street_ac
    import track_ac

    addon = os.environ.get("RK_KN5_ADDON")
    if not addon or not (Path(addon) / "__init__.py").exists():
        pytest.skip("RK_KN5_ADDON pole seatud (git clone moppius/blender-assetto-corsa-tools)")
    out = _track_fixture(tmp_path)
    res = tmp_path / "res"
    blend = res / "rakvere.blend"
    bpy.ops.wm.read_homefile(use_empty=True)
    build_scene.main(["--out", str(out), "--save", str(blend)])
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    track_ac.main(["--out", str(out), "--textures", str(res / "tex"), "--save", str(blend), "--tex-res", "64",
                   "--ac-dir", str(res / "ac")])
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    street_ac.main(["--out", str(out), "--textures", str(res / "tex"), "--save", str(blend)])
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    n_obj = len(bpy.data.objects)

    track = res / "rada" / "rakvere"
    kn5_ac.main(["--addon", addon, "--out", str(track), "--src", str(res / "ac")])
    assert len(bpy.data.objects) == n_obj  # ajutised tükid kustutatud
    ini = (track / "models.ini").read_text()
    assert ini.count("[MODEL_") == 3 and "FILE=rakvere.kn5" in ini
    assert ini.index("FILE=rakvere.kn5") < ini.index("FILE=rakvere_linn.kn5")
    for f in ("data/surfaces.ini", "ui/ui_track.json", "map.png", "data/map.ini"):
        assert (track / f).exists(), f

    tex, mats, nodes = _read_kn5(track / "rakvere.kn5")
    by = {m["name"]: m for m in mats}
    assert by["asfalt"]["shader"] == "ksPerPixelNM"
    assert set(by["asfalt"]["tex"]) == {"txDiffuse", "txNormal"}
    assert all(t in tex and tex[t][:4] == b"\x89PNG" for m in mats for t in m["tex"].values())
    assert all(t.endswith(".png") for t in tex), tex.keys()  # ilma laiendita jääb AC-s mustaks
    meshes = [n for n in nodes if n["cls"] == 2]
    road = [n for n in meshes if n["name"].startswith("1ROAD")]
    assert road and abs(road[0]["pos"][:, 1].max() - 0.7) < 1e-3  # Blender Z -> AC Y
    nrm, tan = road[0]["nrm"], road[0]["tan"]
    assert nrm[:, 1].min() > 0.9  # tasane tee: normaal AC +Y
    assert np.abs((nrm * tan).sum(1)).max() < 1e-3  # tangent AC telgedes, normaaliga risti
    assert np.allclose(np.linalg.norm(tan, axis=1), 1, atol=1e-3)
    walls = [n for n in meshes if n["name"].startswith("1WALL")]
    assert walls and not any(n["rend"] or n["cast"] for n in walls)
    assert all(n["maxidx"] < n["nv"] <= 65536 for n in meshes)
    start = next(n for n in nodes if n["name"] == "AC_START_0")
    m = np.array(start["m"]).reshape(4, 4)  # veerg-major: m[3] = nihe
    assert abs(m[3][0] + 100) < 1e-3 and abs(m[3][2]) < 2  # x = -100, AC z = -Blender y
    assert {"AC_PIT_0", "AC_TIME_0_L", "AC_TIME_0_R", "AC_HOTLAP_START_0"} <= {n["name"] for n in nodes}

    _, mats, nodes = _read_kn5(track / "rakvere_linn.kn5")
    assert sum(n["name"].startswith("1GRASS_maastik") for n in nodes if n["cls"] == 2) > 1  # tükeldatud
    _, mats, _ = _read_kn5(track / "rakvere_inventar.kn5")
    lamp = next(m for m in mats if m["name"] == "lamp_klaas")
    assert max(lamp["props"]["ksEmissive"][1]) > 1.0  # latern helendab
    assert "models.ini" in (res / "rada" / "kn5_kontroll.txt").read_text(encoding="utf-8")
