"""Ühine koordinaadiraam: L-EST97 (EPSG:3301) -> lokaalne ENU meetrites.

Reeglid, mida kogu torustik järgib:

* Sisemiselt on koordinaadid ALATI järjekorras (Easting, Northing, kõrgus).
  EPSG:3301 ametlik telgede järjekord on (Northing, Easting); pyproj-is
  kasutame seetõttu alati ``always_xy=True``.
* Kõik nihutused tehakse float64-s. Alles lokaalsed (väikesed) väärtused
  võivad minna float32 kujule (PLY, Blender).
* ``origin.json`` lukustatakse esimesel loomisel. Seda ei muudeta enam kunagi,
  sest iga hilisem fotogrammeetria, kaamerapoos ja rajafail sõltub sellest.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
from pyproj import Transformer

CRS = "EPSG:3301"

# Eesti piirides: Easting ~ 300 000 ... 800 000, Northing ~ 6 300 000 ... 6 700 000
_E_RANGE = (250_000.0, 850_000.0)
_N_RANGE = (6_250_000.0, 6_750_000.0)

_TO_LEST = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
_TO_WGS = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)


def wgs84_to_lest(lon, lat):
    """(lon, lat) -> (Easting, Northing). Pane tähele: lon enne lat."""
    return _TO_LEST.transform(lon, lat)


def lest_to_wgs84(e, n):
    """(Easting, Northing) -> (lon, lat)."""
    return _TO_WGS.transform(e, n)


def _in(v, rng) -> bool:
    return rng[0] <= v <= rng[1]


def detect_axis_swap(a: np.ndarray, b: np.ndarray) -> bool:
    """Tagastab True, kui (a, b) on järjekorras (Northing, Easting).

    Otsustab mediaani järgi, mitte ühe punkti järgi, ja keeldub, kui
    kumbki järjekord ei sobi Eesti vahemikku (nt juba nihutatud andmed).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0:
        return False
    ma, mb = float(np.median(a)), float(np.median(b))
    if _in(ma, _E_RANGE) and _in(mb, _N_RANGE):
        return False
    if _in(ma, _N_RANGE) and _in(mb, _E_RANGE):
        return True
    raise ValueError(
        f"Koordinaadid ({ma:.1f}, {mb:.1f}) ei ole L-EST97 vahemikus. "
        "Kas fail on juba nihutatud või teises CRS-is?"
    )


def normalize_en(a, b):
    """Tagastab (Easting, Northing) massiivid, vahetades telgi vajadusel."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return (b, a) if detect_axis_swap(a, b) else (a, b)


@dataclass(frozen=True)
class Origin:
    x0_easting: float
    y0_northing: float
    z0_elevation: float
    crs: str = CRS
    axis_order: str = "ENU (+X Easting, +Y Northing, +Z EH2000)"
    note: str = "LUKUSTATUD. Ära muuda: kõik lokaalsed failid sõltuvad sellest."

    # ---- teisendused -------------------------------------------------
    def to_local(self, e, n, z=None):
        e = np.asarray(e, dtype=np.float64) - self.x0_easting
        n = np.asarray(n, dtype=np.float64) - self.y0_northing
        if z is None:
            return e, n
        return e, n, np.asarray(z, dtype=np.float64) - self.z0_elevation

    def to_world(self, x, y, z=None):
        e = np.asarray(x, dtype=np.float64) + self.x0_easting
        n = np.asarray(y, dtype=np.float64) + self.y0_northing
        if z is None:
            return e, n
        return e, n, np.asarray(z, dtype=np.float64) + self.z0_elevation

    def wgs84_to_local(self, lat, lon, z_eh2000=None):
        """GPS / kaamerapoosi teisendus samasse nullpunkti (lat, lon järjekorras)."""
        e, n = wgs84_to_lest(lon, lat)
        return self.to_local(e, n, z_eh2000)

    # ---- salvestus ----------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        lon, lat = lest_to_wgs84(self.x0_easting, self.y0_northing)
        d["wgs84_reference"] = {"lat": round(float(lat), 7), "lon": round(float(lon), 7)}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Origin":
        if d.get("crs", CRS) != CRS:
            raise ValueError(f"origin.json CRS peab olema {CRS}, leidsin {d.get('crs')}")
        return cls(
            x0_easting=float(d["x0_easting"]),
            y0_northing=float(d["y0_northing"]),
            z0_elevation=float(d["z0_elevation"]),
        )


def origin_from_points(e: Iterable[float], n: Iterable[float], z0: float, snap_m: float = 10.0) -> Origin:
    """Nullpunkt = punktide piirkasti kese, ümardatud ``snap_m`` meetrini.

    Ümar nullpunkt on inimloetav ja hoiab lokaalsed koordinaadid
    sümmeetrilised (float32 täpsus on parim nullpunkti lähedal).
    """
    e = np.asarray(list(e), dtype=np.float64)
    n = np.asarray(list(n), dtype=np.float64)
    if detect_axis_swap(e, n):
        raise ValueError("origin_from_points ootab (Easting, Northing) järjekorda")
    cx = (e.min() + e.max()) / 2.0
    cy = (n.min() + n.max()) / 2.0
    return Origin(
        x0_easting=float(np.round(cx / snap_m) * snap_m),
        y0_northing=float(np.round(cy / snap_m) * snap_m),
        z0_elevation=float(z0),
    )


def load_origin(path: Path) -> Origin:
    return Origin.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_origin_once(origin: Origin, path: Path) -> Origin:
    """Kirjutab origin.json ainult siis, kui seda veel pole.

    Kui fail on olemas, tagastab olemasoleva (lukustatud) väärtuse ja hoiatab,
    kui uus arvutus erineb sellest.
    """
    path = Path(path)
    if path.exists():
        locked = load_origin(path)
        if (locked.x0_easting, locked.y0_northing, locked.z0_elevation) != (
            origin.x0_easting, origin.y0_northing, origin.z0_elevation
        ):
            print(
                f"[ORIGIN] {path.name} on juba lukustatud "
                f"(E={locked.x0_easting}, N={locked.y0_northing}, Z={locked.z0_elevation}); "
                "uut väärtust ei kirjutata."
            )
        return locked
    path.write_text(json.dumps(origin.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ORIGIN] Lukustatud uus nullpunkt: {path}")
    return origin
