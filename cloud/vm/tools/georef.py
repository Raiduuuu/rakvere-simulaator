"""Fotode EXIF GPS -> origin.json lokaalsed koordinaadid COLMAP model_aligner'i jaoks.

    python georef.py <images-kaust> <origin.json> > georef.txt

Väljund: "<pilt suhtelise teega> X Y Z" ridadena (X ida, Y põhi, Z üles, meetrid).
Kõrguse puudumisel kasutatakse origin.json Z0 + 1,6 m (käeshoitav kaamera).
Pildi koordinaadid on kaamera asukohad, mitte objekti omad.
Telefoni GPS on ~3-5 m täpne: joondus annab õige mõõtkava ja suuna, lõplik
peenjoondus käib Blenderis LiDAR-i vastu.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXT = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}


def _rat(v) -> float:
    try:
        return float(v)
    except TypeError:
        return float(v[0]) / float(v[1])


def exif_gps(path: Path):
    from PIL import Image

    try:
        with Image.open(path) as im:
            gps = im.getexif().get_ifd(0x8825)
    except Exception:
        return None
    if not gps or 2 not in gps or 4 not in gps:
        return None
    lat = sum(_rat(x) / 60 ** i for i, x in enumerate(gps[2]))
    lon = sum(_rat(x) / 60 ** i for i, x in enumerate(gps[4]))
    if gps.get(1, "N") in ("S", b"S"):
        lat = -lat
    if gps.get(3, "E") in ("W", b"W"):
        lon = -lon
    alt = _rat(gps[6]) if 6 in gps else None
    if alt is not None and gps.get(5) in (1, b"\x01"):
        alt = -alt
    return lat, lon, alt


def main(argv=None):
    argv = argv or sys.argv[1:]
    images, origin_path = Path(argv[0]), Path(argv[1])
    o = json.loads(origin_path.read_text(encoding="utf-8"))
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4326", o.get("crs", "EPSG:3301"), always_xy=True)
    e0, n0, z0 = o["x0_easting"], o["y0_northing"], o["z0_elevation"]
    n = 0
    for p in sorted(images.rglob("*")):
        if p.suffix.lower() not in EXT:
            continue
        g = exif_gps(p)
        if g is None:
            continue
        lat, lon, alt = g
        e, nn = tr.transform(lon, lat)
        # Telefonid kirjutavad kõrguse merepinnast (~EH2000), aga see on ±5-15 m ebatäpne.
        # Rakvere trassi ala on 70-110 m; väljaspool seda kasutame Z0 + 1,6 m.
        z = alt if alt is not None and 50 < alt < 130 else z0 + 1.6
        print(f"{p.relative_to(images).as_posix()} {e - e0:.3f} {nn - n0:.3f} {z - z0:.3f}")
        n += 1
    print(f"[georef] {n} GPS-iga pilti", file=sys.stderr)


if __name__ == "__main__":
    main()
