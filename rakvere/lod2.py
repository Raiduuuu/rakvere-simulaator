"""MaRu LOD2 hooned -> lokaalne OBJ.

CityGML on eelistatud allikas: koordinaadid on üheselt (E, N, H) või
(N, E, H) ja pinnatüüp (katus/sein/põrand) on teada. OBJ-i puhul ei tea me
eksportija teljekokkulepet ette, seega tuvastame selle väärtusvahemike järgi.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from lxml import etree

from .coords import Origin, _E_RANGE, _N_RANGE, detect_axis_swap

_Z_RANGE = (-50.0, 400.0)  # EH2000 kõrgused Eestis

_SURFACE_MTL = {
    "RoofSurface": "LOD2_Katus",
    "WallSurface": "LOD2_Sein",
    "GroundSurface": "LOD2_Pohi",
    "ClosureSurface": "LOD2_Sein",
}


def _in(v, rng):
    return rng[0] <= v <= rng[1]


# -----------------------------------------------------------------------------
# CityGML
# -----------------------------------------------------------------------------
def _ring_coords(ring_el) -> np.ndarray | None:
    pos_list = ring_el.xpath(".//*[local-name()='posList']")
    if pos_list:
        el = pos_list[0]
        dim = int(el.get("srsDimension") or ring_el.get("srsDimension") or 3)
        nums = np.fromstring(el.text or "", sep=" ", dtype=np.float64)
    else:
        pos = ring_el.xpath(".//*[local-name()='pos']")
        if not pos:
            return None
        dim = 3
        nums = np.concatenate([np.fromstring(p.text or "", sep=" ") for p in pos])
    if dim != 3 or nums.size < 9 or nums.size % 3:
        return None
    pts = nums.reshape(-1, 3)
    if len(pts) > 3 and np.allclose(pts[0], pts[-1], atol=1e-4):
        pts = pts[:-1]
    return pts if len(pts) >= 3 else None


def _surface_type(poly_el) -> str:
    for anc in poly_el.iterancestors():
        name = etree.QName(anc).localname
        if name in _SURFACE_MTL:
            return name
        if name in ("Building", "BuildingPart"):
            break
    return "WallSurface"


def process_citygml(gml_paths: list[Path], origin: Origin, bbox, out_obj: Path, skip_ground: bool = True) -> int:
    """Kõik GML failid ühte OBJ-i, iga hoone eraldi objektina. Tagastab hoonete arvu."""
    min_e, min_n, max_e, max_n = bbox
    vcount = 0
    kept = 0
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    with open(out_obj, "w", encoding="utf-8", newline="\n") as out:
        out.write("# MaRu CityGML LOD2 lokaalses nullpunktis (+X ida, +Y põhi, +Z üles)\n")
        out.write(f"mtllib {out_obj.with_suffix('.mtl').name}\n")
        for gml in gml_paths:
            swapped: bool | None = None
            ctx = etree.iterparse(str(gml), events=("end",), tag="{*}Building")
            for _, bldg in ctx:
                bid = bldg.get("{http://www.opengis.net/gml}id") or f"hoone_{kept + 1}"
                bid = re.sub(r"[^A-Za-z0-9_.-]", "_", bid)
                polys = []
                for poly in bldg.xpath(".//*[local-name()='Polygon']"):
                    st = _surface_type(poly)
                    if skip_ground and st == "GroundSurface":
                        continue
                    ext = poly.xpath("./*[local-name()='exterior']")
                    if not ext:
                        continue
                    pts = _ring_coords(ext[0])
                    if pts is not None:
                        polys.append((st, pts))
                if polys:
                    allpts = np.vstack([p for _, p in polys])
                    if swapped is None:
                        swapped = detect_axis_swap(allpts[:, 0], allpts[:, 1])
                    e = allpts[:, 1] if swapped else allpts[:, 0]
                    n = allpts[:, 0] if swapped else allpts[:, 1]
                    ce, cn = e.mean(), n.mean()
                    if min_e <= ce <= max_e and min_n <= cn <= max_n:
                        out.write(f"o {bid}\n")
                        cur = None
                        for st, pts in polys:
                            pe = pts[:, 1] if swapped else pts[:, 0]
                            pn = pts[:, 0] if swapped else pts[:, 1]
                            lx, ly, lz = origin.to_local(pe, pn, pts[:, 2])
                            mtl = _SURFACE_MTL[st]
                            if mtl != cur:
                                out.write(f"usemtl {mtl}\n")
                                cur = mtl
                            for a, b, c in zip(lx, ly, lz):
                                out.write(f"v {a:.3f} {b:.3f} {c:.3f}\n")
                            idx = range(vcount + 1, vcount + len(pts) + 1)
                            out.write("f " + " ".join(map(str, idx)) + "\n")
                            vcount += len(pts)
                        kept += 1
                bldg.clear()
                while bldg.getprevious() is not None:
                    del bldg.getparent()[0]
    out_obj.with_suffix(".mtl").write_text(
        "newmtl LOD2_Katus\nKd 0.55 0.25 0.2\n\nnewmtl LOD2_Sein\nKd 0.85 0.82 0.75\n\nnewmtl LOD2_Pohi\nKd 0.3 0.3 0.3\n",
        encoding="utf-8",
    )
    print(f"[LOD2 GML] {kept} hoonet -> {out_obj.name}")
    return kept


# -----------------------------------------------------------------------------
# OBJ (teljekokkulepe tuvastatakse)
# -----------------------------------------------------------------------------
def detect_obj_axes(verts: np.ndarray) -> tuple[tuple[int, float], tuple[int, float], tuple[int, float]]:
    """Tagastab ((veerg, märk) E jaoks, ... N jaoks, ... Z jaoks).

    Tuntud variandid: (E, N, Z), (N, E, Z), Y-up (E, Z, -N) ja (E, Z, N).
    Kui koordinaadid on juba nihutatud (väikesed arvud), tõstab vea.
    """
    med = np.median(verts, axis=0)
    roles: dict[str, tuple[int, float]] = {}
    for col in range(3):
        v = med[col]
        if _in(abs(v), _N_RANGE):
            roles["N"] = (col, float(np.sign(v)))
        elif _in(abs(v), _E_RANGE):
            roles["E"] = (col, float(np.sign(v)))
    if "E" not in roles or "N" not in roles:
        raise ValueError(
            f"OBJ tippude mediaan {med.round(1).tolist()} ei sisalda L-EST97 E/N väärtusi. "
            "Fail on tõenäoliselt juba eksportija poolt nihutatud; kasuta CityGML-i "
            "või uuri eksportija nihet (vaata faili päist)."
        )
    zcol = ({0, 1, 2} - {roles["E"][0], roles["N"][0]}).pop()
    if not _in(med[zcol], _Z_RANGE):
        raise ValueError(f"OBJ kõrgusveeru mediaan {med[zcol]:.1f} ei ole usutav EH2000 kõrgus")
    return roles["E"], roles["N"], (zcol, 1.0)


def process_lod2_obj(obj_in: Path, origin: Origin, bbox, out_obj: Path) -> int:
    """Lõikab ja nihutab OBJ hooned. vt/vn ja materjaliviited jäetakse ära
    (MaRu LOD2 on tekstuurideta; normaalid arvutab Blender uuesti)."""
    min_e, min_n, max_e, max_n = bbox
    verts = []
    faces: list[tuple[str | None, list[int]]] = []
    objects: list[tuple[str, int]] = []  # (nimi, esimene tahk)
    with open(obj_in, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                faces.append((None, idx))
            elif line.startswith(("o ", "g ")):
                objects.append((line.split(maxsplit=1)[1].strip() if len(line.split()) > 1 else "obj", len(faces)))
    V = np.asarray(verts, dtype=np.float64)
    if V.size == 0:
        return 0
    (ec, es), (nc, ns), (zc, _) = detect_obj_axes(V)
    E, N, Z = V[:, ec] * es, V[:, nc] * ns, V[:, zc]
    if (ec, nc, zc) != (0, 1, 2) or es < 0 or ns < 0:
        print(f"[LOD2 OBJ] Teljed tuvastatud: E=veerg{ec}{'(-)' if es < 0 else ''}, "
              f"N=veerg{nc}{'(-)' if ns < 0 else ''}, Z=veerg{zc}")
    lx, ly, lz = origin.to_local(E, N, Z)

    if not objects or objects[0][1] != 0:
        objects.insert(0, ("hooned", 0))
    bounds = [o[1] for o in objects[1:]] + [len(faces)]
    remap: dict[int, int] = {}
    out_lines: list[str] = []
    new_verts: list[int] = []
    kept = 0
    for (name, start), end in zip(objects, bounds):
        group = faces[start:end]
        if not group:
            continue
        ids = np.unique(np.concatenate([np.asarray(fi) for _, fi in group]))
        if not (min_e <= E[ids].mean() <= max_e and min_n <= N[ids].mean() <= max_n):
            continue
        out_lines.append(f"o {re.sub(r'[^A-Za-z0-9_.-]', '_', name)}\n")
        for _, fi in group:
            for i in fi:
                if i not in remap:
                    new_verts.append(i)
                    remap[i] = len(new_verts)
            out_lines.append("f " + " ".join(str(remap[i]) for i in fi) + "\n")
        kept += 1
    with open(out_obj, "w", encoding="utf-8", newline="\n") as f:
        f.write("# MaRu LOD2 (OBJ) lokaalses nullpunktis (+X ida, +Y põhi, +Z üles)\n")
        for i in new_verts:
            f.write(f"v {lx[i]:.3f} {ly[i]:.3f} {lz[i]:.3f}\n")
        f.writelines(out_lines)
    print(f"[LOD2 OBJ] {kept} objekti, {len(new_verts):,} tippu -> {out_obj.name}")
    return kept
