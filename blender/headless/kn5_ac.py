"""Assetto Corsa rada otse Blenderist KN5-ks (ilma ksEditorita), mooduliteks models.ini kaudu.

    blender -b rakvere.blend -P blender/headless/kn5_ac.py -- --addon <kn5 eksportija kaust> \
        --out <rada>/rakvere [--src <export_ac väljund>] [--modules "fail=Kollektsioon,...;..."]

KN5 kirjutaja on moppius/blender-assetto-corsa-tools (GPL-3, Thomas Hagnhofer'i kn5exporter);
seda ei hoita repos, pilvemasin kloonib selle kindla commit'iga (cloud/vm/jobs/blender.sh).

* Moodulid (vaikimisi, vt MODULES): tee + füüsika + AC ankrud ühes väikeses failis, linn ja
  inventar eraldi. models.ini seob need üheks rajaks. Tee-moodul kannab raja kausta nime
  (<rada>.kn5): acs.exe kontrollib selle faili olemasolu ("TRACK NOT FOUND"), models.ini
  olemasolul laeb ta mudelid siiski models.ini järgi.
* Materjalid: pildisõlm, mis läheb Normal Map sõlme (või Non-Color) -> txNormal ja shader
  ksPerPixelNM; muu pilt -> txDiffuse ja ksPerPixel. Tekstuurita materjalile tehakse 4x4 PNG
  põhivärvist. ksSpecular/ksSpecularEXP karedusest, ksEmissive heleduse järgi (laternad, foorid).
* 1WALL_* on nähtamatud (renderable=False, varju ei heida); märgistus varju ei heida.
* Liiga suured meshid tükeldatakse export_ac.split_grid'iga (--tile m), .blend jääb puutumata.
* --src kaustast kopeeritakse ui/, data/ ja map.png; data/surfaces.ini tuleb config/ac/ alt.
"""
from __future__ import annotations

import argparse
import importlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from _common import log, script_args  # noqa: E402
from export_ac import gather  # noqa: E402

MODULES = "{rada}=Rada,Seinad,Margid,AC;rakvere_linn=MaRu,Fassaadid,Hero;rakvere_inventar=Puud,Inventar"
ADDON_COMMIT = "5f0c163cd75f071b21b7f8f98651d50870cf8e85"


def load_addon(path: Path):
    """Registreeri KN5 eksportija (pakett kaustanimega, nt kn5_exporter) ja tagasta selle moodul."""
    path = path.resolve()
    if not (path / "__init__.py").exists():
        raise SystemExit(f"KN5 eksportijat pole: {path} (git clone https://github.com/moppius/blender-assetto-corsa-tools)")
    patch_addon(path)
    sys.path.insert(0, str(path.parent))
    mod = importlib.import_module(path.name)
    if not hasattr(bpy.types.Material, "assettoCorsa"):
        mod.register()
    return importlib.import_module(f"{path.name}.exporter")


# Addoni node_writer kirjutab normaali objekti lokaalteljestikus ja tangendi Blenderi telgedes
# (konverteerimata). Pööratud/skaleeritud objektidel ja kõigil ksPerPixelNM pindadel annab see
# AC-s vale valguse -> parandame lähtekoodi enne importi (kindel commit, vt blender.sh).
_NW_PATCH = [
    ("            matrix = obj.matrix_world\n",
     "            matrix = obj.matrix_world\n"
     "            nmat = matrix.to_3x3().inverted_safe().transposed()\n"
     "            tmat = matrix.to_3x3()\n"),
    ("converted_normal = convert_vector3(loop.normal)",
     "converted_normal = convert_vector3((nmat @ loop.normal).normalized())"),
    ("tangent = loop.tangent\n",
     "tangent = convert_vector3((tmat @ loop.tangent).normalized())\n"),
]


def patch_addon(path: Path) -> None:
    f = path / "exporter" / "node_writer.py"
    src = f.read_text(encoding="utf-8")
    if "nmat @ loop.normal" in src:
        return
    for old, new in _NW_PATCH:
        if src.count(old) != 1:
            raise SystemExit(f"KN5 addoni paik ei sobi ({old.strip()[:40]}...), kontrolli commit'i")
        src = src.replace(old, new)
    f.write_text(src, encoding="utf-8")
    for pyc in (path / "exporter" / "__pycache__").glob("node_writer*.pyc"):
        pyc.unlink()


# --- materjalid ------------------------------------------------------------------------
def _bsdf(mat):
    if not mat.node_tree:
        return None
    return next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)


def _inp(bsdf, *names, default=None):
    for n in names:
        if bsdf is not None and n in bsdf.inputs:
            return bsdf.inputs[n].default_value
    return default


def _is_normal(node) -> bool:
    for link in node.outputs["Color"].links:
        if link.to_node.type == "NORMAL_MAP":
            return True
    img = node.image
    return bool(img and img.colorspace_settings.name == "Non-Color" and not node.outputs["Color"].links)


def _srgb(c: float) -> float:
    c = max(0.0, min(1.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def solid_image(mat, tex_dir: Path):
    bsdf = _bsdf(mat)
    rgb = list(_inp(bsdf, "Base Color", default=mat.diffuse_color))[:3]
    name = f"{mat.name}_varv"
    img = bpy.data.images.get(name) or bpy.data.images.new(name, 4, 4, alpha=False)
    px = np.tile([_srgb(c) for c in rgb] + [1.0], 16).astype(np.float32)
    img.pixels.foreach_set(px)
    tex_dir.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(tex_dir.resolve() / f"{name}.png")
    img.file_format = "PNG"
    img.save()
    return img


def ac_name(img, suffix: str = ".png") -> None:
    """AC/CSP tunneb KN5 sees tekstuuri vormingu nime laiendi järgi: nimi ilma .png/.dds-ita
    jääb mängus laadimata (pind must). Pildi nimi = KN5 tekstuuri nimi."""
    if Path(img.name).suffix.lower() in (".png", ".dds"):
        return
    stem, k = Path(img.name).stem.replace("/", "_").replace(".", "_"), 0
    new = f"{stem}{suffix}"
    while (other := bpy.data.images.get(new)) is not None and other != img:
        k += 1
        new = f"{stem}_{k}{suffix}"
    img.name = new


def png_ready(img, tex_dir: Path) -> None:
    """KN5 kirjutaja pakib PNG/DDS faili otse; muu (JPEG, TIFF, genereeritud) -> PNG koopia tex_dir'i.
    Lõpuks saab pildi nimi laiendi (.png/.dds), muidu AC tekstuuri ei laadi."""
    raw = img.filepath_raw or img.filepath
    path = Path(bpy.path.abspath(raw)).resolve() if raw else None
    if img.packed_file is None and path and path.exists() and path.suffix.lower() in (".png", ".dds"):
        img.filepath = str(path)
        img.reload()
        if img.size[0] > 0:  # laaditud -> file_format = PNG/DDS
            ac_name(img, path.suffix.lower())
            return
    if img.size[0] == 0:
        raise RuntimeError(f"pildil {img.name} pole andmeid ({raw})")
    tex_dir.mkdir(parents=True, exist_ok=True)
    out = tex_dir.resolve() / f"{Path(img.name).stem.replace('/', '_')}.png"
    img.filepath_raw = str(out)
    img.file_format = "PNG"
    img.save()
    if img.packed_file is not None:
        img.unpack(method="REMOVE")
    img.filepath = str(out)
    img.reload()
    ac_name(img)


def setup_material(mat, tex_dir: Path) -> str:
    ac = mat.assettoCorsa
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = [n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image]
    diffuse = [n for n in nodes if not _is_normal(n)]
    normal = [n for n in nodes if _is_normal(n)]
    # KN5 kirjutaja võtab materjali iga pildisõlme -> üleliigsed ja tühjad eemaldatakse
    # (ainult selles protsessis, .blend'i ei salvestata)
    for n in [n for n in nt.nodes if n.type == "TEX_IMAGE" and not n.image] + diffuse[1:] + normal[1:]:
        nt.nodes.remove(n)
    diffuse, normal = diffuse[:1], normal[:1]
    if not diffuse:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = solid_image(mat, tex_dir)
        tex.location = (-900, 500)
        diffuse = [tex]
    diffuse[0].assettoCorsa.shaderInputName = "txDiffuse"
    png_ready(diffuse[0].image, tex_dir)
    if normal:
        normal[0].assettoCorsa.shaderInputName = "txNormal"
        png_ready(normal[0].image, tex_dir)
    ac.shaderName = "ksPerPixelNM" if normal else "ksPerPixel"

    bsdf = _bsdf(mat)
    rough = float(_inp(bsdf, "Roughness", default=0.6))
    metal = float(_inp(bsdf, "Metallic", default=0.0))
    gloss = 1.0 - rough
    emit_col = list(_inp(bsdf, "Emission Color", "Emission", default=(0, 0, 0, 1)))[:3]
    emit_str = float(_inp(bsdf, "Emission Strength", default=1.0))
    emis = [_srgb(c) * emit_str * 4.0 for c in emit_col] if max(emit_col) > 0 else [0.0, 0.0, 0.0]
    # ortofoto (maapind, katused) on päikesevalgusega pildistatud ja aprillikuu kuiv rohi on hele:
    # sama valgustus kui fassaadidel teeb AC-s maapinna peaaegu valgeks -> tumedam ja vähem päikest
    photo = "orto" in Path(diffuse[0].image.name).stem.lower() or "ortofoto" in mat.name.lower()
    props = {
        "ksAmbient": 0.3 if photo else 0.45,
        "ksDiffuse": 0.22 if photo else 0.45,
        "ksSpecular": round(min(0.35, 0.02 + 0.3 * gloss * gloss + 0.15 * metal), 3),
        "ksSpecularEXP": round(4 + 60 * gloss * gloss, 1),
        "ksEmissive": emis,
        "ksAlphaRef": 0.0,
    }
    ac.shaderProperties.clear()
    for name, val in props.items():
        p = ac.shaderProperties.add()
        p.name = name
        if isinstance(val, list):
            p.valueC = val
        else:
            p.valueA = val
    return ac.shaderName


def setup_object(o) -> None:
    ac = o.assettoCorsa
    name = o.name.upper()
    if name.startswith("1WALL"):
        ac.renderable = False
        ac.castShadows = False
    elif o.users_collection and o.users_collection[0].name == "Margid":
        ac.castShadows = False


def ensure_material(o) -> None:
    """KN5 nõuab igale kolmnurgale materjali: tühjad pesad -> hall (maastik roheline) põhimaterjal."""
    me = o.data
    if me.materials and all(m is not None for m in me.materials):
        return
    grass = o.name.upper().startswith("1GRASS")
    name = "kn5_muru" if grass else "kn5_hall"
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = _bsdf(m)
    col = (0.09, 0.16, 0.05, 1) if grass else (0.3, 0.3, 0.3, 1)
    bsdf.inputs["Base Color"].default_value = col
    bsdf.inputs["Roughness"].default_value = 0.95
    if not me.materials:
        me.materials.append(m)
    for i, mm in enumerate(me.materials):
        if mm is None:
            me.materials[i] = m


def ensure_uv(o) -> None:
    """KN5 kirjutaja arvutab tangendid -> UV kaart peab olemas olema (planaarne maailma XY / 4 m)."""
    me = o.data
    if me.uv_layers:
        return
    uv = me.uv_layers.new(name="UVMap")
    nl = len(me.loops)
    lv = np.empty(nl, dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ np.array(o.matrix_world)[:3, :3].T
    uv.data.foreach_set("uv", (co[lv][:, :2] / 4.0).ravel())


# --- KN5 kirjutamine ------------------------------------------------------------------
class _Data:
    def __init__(self, objs, mats):
        self.objects = objs
        self.materials = mats
        self.images = bpy.data.images


class _Ctx:
    """KN5 kirjutaja loeb context.blend_data.objects/materials -> ainult mooduli objektid."""

    def __init__(self, objs, mats):
        self.scene = bpy.context.scene
        self.blend_data = _Data(objs, mats)


def write_kn5(exporter, objs, path: Path) -> list[str]:
    mats = []
    for o in objs:
        if o.type == "MESH":
            for s in o.material_slots:
                if s.material and s.material not in mats:
                    mats.append(s.material)
    warnings: list[str] = []
    ctx = _Ctx(objs, mats)
    with open(path, "wb") as f:
        exporter.KN5FileWriter(f, ctx, {}, warnings).write()
    return warnings


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="kn5_ac.py")
    ap.add_argument("--addon", required=True, type=Path, help="blender-assetto-corsa-tools kaust")
    ap.add_argument("--out", required=True, type=Path, help="raja kaust (nt .../rakvere)")
    ap.add_argument("--src", type=Path, help="export_ac väljund (ui/, data/, map.png)")
    ap.add_argument("--modules", default=MODULES)
    ap.add_argument("--tile", type=float, default=100.0)
    ap.add_argument("--textures", type=Path, help="kuhu tekivad PNG koopiad (vaikimisi <out>/../kn5_tex)")
    ap.add_argument("--surfaces", type=Path, default=HERE.parent.parent / "config" / "ac" / "surfaces.ini")
    a = ap.parse_args(argv)
    exporter = load_addon(a.addon)
    tex_dir = a.textures or a.out.parent / "kn5_tex"
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("*.kn5"):
        old.unlink()

    modules = []
    for part in [p.strip() for p in a.modules.split(";") if p.strip()]:
        fname, cols = part.split("=")
        modules.append((fname.strip().replace("{rada}", a.out.name), [c.strip() for c in cols.split(",") if c.strip()]))

    report, temp, written = [], [], []
    shaders: dict[str, str] = {}
    for fname, cols in modules:
        objs = []
        for c in cols:
            o, t = gather(c, a.tile)
            objs += o
            temp += t
        objs = [o for o in dict.fromkeys(objs) if not o.name.startswith("__")]
        if not objs:
            log(f"{fname}: kollektsioonid {cols} tühjad, jätan vahele")
            continue
        for o in objs:
            if o.type == "MESH":
                ensure_material(o)
                ensure_uv(o)
                setup_object(o)
                for s in o.material_slots:
                    if s.material and s.material.name not in shaders:
                        shaders[s.material.name] = setup_material(s.material, tex_dir)
        path = a.out / f"{fname}.kn5"
        warn = write_kn5(exporter, objs, path)
        nmesh = sum(o.type == "MESH" for o in objs)
        line = f"{path.name}: {nmesh} meshi, {len(objs) - nmesh} ankrut, {path.stat().st_size / 1e6:.1f} MB"
        log(line)
        report.append(line)
        report += [f"  ! {w.splitlines()[0]}" for w in warn if not w.startswith("Ignoring unused")][:20]
        written.append(path.name)
    for o in temp:
        me = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.meshes.remove(me)
    if not written:
        raise SystemExit("KN5: midagi pole eksportida")

    ini = []
    for k, name in enumerate(written):
        ini += [f"[MODEL_{k}]", f"FILE={name}", "POSITION=0,0,0", "ROTATION=0,0,0", ""]
    (a.out / "models.ini").write_text("\n".join(ini), encoding="utf-8")
    if f"{a.out.name}.kn5" not in written:
        log(f"HOIATUS: {a.out.name}.kn5 puudub, AC ütleb TRACK NOT FOUND")

    if a.src and a.src.exists():
        for sub in ("ui", "data"):
            if (a.src / sub).is_dir():
                shutil.copytree(a.src / sub, a.out / sub, dirs_exist_ok=True)
        if (a.src / "map.png").exists():
            shutil.copy(a.src / "map.png", a.out / "map.png")
    if a.surfaces.exists():
        (a.out / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy(a.surfaces, a.out / "data" / "surfaces.ini")
    nm = sum(s == "ksPerPixelNM" for s in shaders.values())
    report.append(f"materjalid: {len(shaders)} ({nm} ksPerPixelNM, {len(shaders) - nm} ksPerPixel)")
    report.append(f"models.ini: {', '.join(written)}")
    report.append("Paki kaust content/tracks/ alla. AI joon: sõida Practice'is ring ja salvesta ai/fast_lane.ai.")
    (a.out.parent / "kn5_kontroll.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    for line in report[-3:]:
        log(line)


if __name__ == "__main__":
    main(script_args())
