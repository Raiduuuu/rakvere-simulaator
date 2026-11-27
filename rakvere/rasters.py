"""DTM ja ortofoto: kaardilehtede liitmine, lõikamine, OBJ/PNG eksport."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.transform import Affine
from scipy import ndimage

from .coords import CRS, Origin


# -----------------------------------------------------------------------------
# Kaardilehtede liitmine + lõikamine
# -----------------------------------------------------------------------------
def _check_crs(paths: list[Path]) -> None:
    for p in paths:
        with rasterio.open(p) as src:
            if src.crs is None:
                print(f"[RASTER] Hoiatus: {p.name} ilma CRS-ita, eeldan {CRS}")
            elif src.crs.to_epsg() != 3301:
                raise ValueError(f"{p.name}: CRS on {src.crs}, ootasin {CRS}")


def merge_clip(paths: list[Path], bbox, out_path: Path, resolution: float | None = None) -> Path | None:
    """Liidab kõik lehed ja lõikab ``bbox`` = (min_e, min_n, max_e, max_n) järgi.

    ``rasterio.merge`` teeb mõlemad korraga ega vaja GDAL-i käsurida.
    Kui tahad lehtedest enne virtuaalset mosaiiki (QGIS-is vaatamiseks),
    kasuta ``build_vrt``.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        return None
    _check_crs(paths)
    srcs = [rasterio.open(p) for p in paths]
    try:
        res = (resolution, resolution) if resolution else None
        mosaic, transform = merge(srcs, bounds=bbox, res=res)
        nodata = srcs[0].nodata
    finally:
        for s in srcs:
            s.close()
    # Puhas profiil: allika loomisvalikud (nt MaRu orto PHOTOMETRIC=YCBCR +
    # JPEG pakkimine) ei sobi deflate väljundiga kokku.
    profile = dict(
        driver="GTiff",
        dtype=mosaic.dtype,
        height=mosaic.shape[1],
        width=mosaic.shape[2],
        count=mosaic.shape[0],
        transform=transform,
        crs=CRS,
        compress="deflate",
        tiled=True,
        nodata=nodata,
    )
    if mosaic.shape[0] == 3 and mosaic.dtype == np.uint8:
        profile["photometric"] = "RGB"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mosaic)
    print(f"[RASTER] {len(paths)} lehte -> {out_path.name} ({mosaic.shape[2]}x{mosaic.shape[1]} px)")
    return out_path


def build_vrt(paths: list[Path], out_vrt: Path) -> Path | None:
    """Valikuline: GDAL-i VRT mosaiik (vajab gdalbuildvrt käsku PATH-is)."""
    exe = shutil.which("gdalbuildvrt")
    if not exe or not paths:
        return None
    subprocess.run([exe, str(out_vrt), *map(str, paths)], check=True)
    return out_vrt


# -----------------------------------------------------------------------------
# Kõrguste lugemine (teelindi jaoks)
# -----------------------------------------------------------------------------
class HeightSampler:
    """Bilineaarne kõrguse lugemine DTM-ist maailma koordinaatides (E, N)."""

    def __init__(self, dtm_path: Path):
        with rasterio.open(dtm_path) as src:
            z = src.read(1).astype(np.float64)
            nodata = src.nodata
            self.transform: Affine = src.transform
        invalid = ~np.isfinite(z)
        if nodata is not None:
            invalid |= np.isclose(z, nodata)
        if invalid.all():
            raise ValueError(f"{dtm_path}: DTM-is pole ühtegi kehtivat pikslit")
        if invalid.any():
            # täida augud lähima kehtiva piksliga (nt sillad, veekogud)
            idx = ndimage.distance_transform_edt(invalid, return_distances=False, return_indices=True)
            z = z[tuple(idx)]
        self.z = z
        self.inv = ~self.transform

    def __call__(self, e, n) -> np.ndarray:
        e = np.asarray(e, dtype=np.float64)
        n = np.asarray(n, dtype=np.float64)
        a = self.inv
        col = a.a * e + a.b * n + a.c
        row = a.d * e + a.e * n + a.f
        # piksli keskpunkt on (row+0.5, col+0.5)
        coords = np.vstack([np.ravel(row) - 0.5, np.ravel(col) - 0.5])
        out = ndimage.map_coordinates(self.z, coords, order=1, mode="nearest")
        return out.reshape(e.shape)


# -----------------------------------------------------------------------------
# Ortofoto -> 8-bit PNG
# -----------------------------------------------------------------------------
def to_uint8(rgb: np.ndarray, low_pct: float = 0.5, high_pct: float = 99.5) -> np.ndarray:
    """Teisendab (bands, h, w) massiivi 8-bitiseks.

    8-bit jääb muutmata. 16-bit (või float) skaleeritakse ühiste
    protsentiilidega üle kõigi kanalite, et värvitasakaal säiliks.
    """
    if rgb.dtype == np.uint8:
        return rgb
    a = rgb.astype(np.float64)
    valid = a[np.isfinite(a) & (a > 0)]
    if valid.size == 0:
        return np.zeros(rgb.shape, dtype=np.uint8)
    lo, hi = np.percentile(valid, [low_pct, high_pct])
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((a - lo) / (hi - lo) * 255.0, 0, 255)
    return np.nan_to_num(out).round().astype(np.uint8)


def export_ortho_png(ortho_tif: Path, out_png: Path, max_px: int = 8192):
    """Salvestab lõigatud ortofoto PNG-na; tagastab selle piirid (l, b, r, t)."""
    from PIL import Image

    with rasterio.open(ortho_tif) as src:
        scale = max(src.width, src.height) / max_px
        if scale > 1:
            h, w = int(round(src.height / scale)), int(round(src.width / scale))
        else:
            h, w = src.height, src.width
        bands = [1, 2, 3] if src.count >= 3 else [1]
        data = src.read(bands, out_shape=(len(bands), h, w), resampling=rasterio.enums.Resampling.average)
        bounds = tuple(src.bounds)
        src_dtype = src.dtypes[0]
    img8 = to_uint8(data)
    if img8.shape[0] == 1:
        img = Image.fromarray(img8[0], mode="L")
    else:
        img = Image.fromarray(np.moveaxis(img8, 0, -1), mode="RGB")
    img.save(out_png)
    print(f"[ORTO] {out_png.name}: {w}x{h} px (allikas {src_dtype})")
    return bounds


# -----------------------------------------------------------------------------
# DTM -> OBJ maastikuvõrk
# -----------------------------------------------------------------------------
def export_dtm_obj(
    dtm_tif: Path,
    origin: Origin,
    out_obj: Path,
    stride: int = 1,
    uv_bounds=None,
    texture_name: str | None = None,
) -> tuple[int, int]:
    """Kirjutab DTM-i lokaalsetes koordinaatides OBJ-ks (Z üles, normaalid üles).

    Tagastab (tippude arv, nelinurkade arv).
    """
    with rasterio.open(dtm_tif) as src:
        elev = src.read(1).astype(np.float64)
        nodata = src.nodata
        tf = src.transform
        if uv_bounds is None:
            uv_bounds = tuple(src.bounds)

    rows = np.arange(0, elev.shape[0], stride)
    cols = np.arange(0, elev.shape[1], stride)
    elev = elev[np.ix_(rows, cols)]
    h, w = elev.shape
    valid = np.isfinite(elev)
    if nodata is not None:
        valid &= ~np.isclose(elev, nodata)

    cc, rr = np.meshgrid(cols + 0.5, rows + 0.5)
    e = tf.c + cc * tf.a + rr * tf.b
    n = tf.f + cc * tf.d + rr * tf.e
    lx, ly, lz = origin.to_local(e, n, elev)

    left, bottom, right, top = uv_bounds
    u = (e - left) / (right - left)
    v = (n - bottom) / (top - bottom)

    vidx = np.zeros((h, w), dtype=np.int64)
    nv = int(valid.sum())
    vidx[valid] = np.arange(1, nv + 1)

    # rida kasvab lõunasse; (r,c)->(r+1,c)->(r+1,c+1)->(r,c+1) on ülalt vaadates vastupäeva
    a, b, c, d = vidx[:-1, :-1], vidx[1:, :-1], vidx[1:, 1:], vidx[:-1, 1:]
    ok = (a > 0) & (b > 0) & (c > 0) & (d > 0)
    quads = np.stack([a[ok], b[ok], c[ok], d[ok]], axis=1)

    out_obj.parent.mkdir(parents=True, exist_ok=True)
    with open(out_obj, "w", encoding="utf-8", newline="\n") as f:
        f.write("# MaRu DTM lokaalses nullpunktis (+X ida, +Y põhi, +Z üles)\n")
        if texture_name:
            mtl = out_obj.with_suffix(".mtl")
            mtl.write_text(
                "newmtl MaRu_Ortofoto\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\n" f"map_Kd {texture_name}\n",
                encoding="utf-8",
            )
            f.write(f"mtllib {mtl.name}\n")
        f.write("o MaRu_DTM\n")
        if texture_name:
            f.write("usemtl MaRu_Ortofoto\n")
        np.savetxt(f, np.column_stack([lx[valid], ly[valid], lz[valid]]), fmt="v %.3f %.3f %.3f")
        np.savetxt(f, np.column_stack([u[valid], v[valid]]), fmt="vt %.6f %.6f")
        np.savetxt(f, np.repeat(quads, 2, axis=1), fmt="f %d/%d %d/%d %d/%d %d/%d")
    print(f"[DTM] {out_obj.name}: {nv:,} tippu, {len(quads):,} nelinurka")
    return nv, len(quads)
