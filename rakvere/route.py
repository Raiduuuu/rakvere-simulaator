"""Trassi keskjoone kokkupanek OSM-i teelõikudest.

Trass on kirjeldatud failis ``config/route.json`` lõikude (``legs``) jadana:
iga lõik on üks OSM way ning sõlmed ``from`` -> ``to``. Nii on sõidusuund
ja lõikude järjekord üheselt määratud ning skript kontrollib, et lõigud
päriselt kokku jooksevad (sama OSM-sõlm), mitte ainult "umbes samas kohas".
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .coords import wgs84_to_lest

OVERPASS_URL = "https://overpass-api.de/api/interpreter"


@dataclass
class Leg:
    way: int
    name: str
    surface: str
    width_m: float
    node_ids: list[int]
    e: np.ndarray  # Easting, float64
    n: np.ndarray  # Northing, float64
    against_oneway: bool = False

    @property
    def length_m(self) -> float:
        return float(np.hypot(np.diff(self.e), np.diff(self.n)).sum())


@dataclass
class Route:
    name: str
    closed: bool
    legs: list[Leg]
    warnings: list[str] = field(default_factory=list)

    def polyline(self):
        """Kogu trass ühe polüjoonena (E, N, lõigu indeks iga tipu kohta).

        Lõikude ühised otsatipud ei kordu. Suletud ringi puhul ei korrata
        ka esimest tippu lõpus.
        """
        es, ns, idx = [], [], []
        for i, leg in enumerate(self.legs):
            start = 0 if i == 0 else 1
            es.append(leg.e[start:])
            ns.append(leg.n[start:])
            idx.append(np.full(len(leg.e) - start, i, dtype=np.int32))
        e, n, k = np.concatenate(es), np.concatenate(ns), np.concatenate(idx)
        if self.closed and np.hypot(e[-1] - e[0], n[-1] - n[0]) < 1e-6:
            e, n, k = e[:-1], n[:-1], k[:-1]
        return e, n, k

    @property
    def length_m(self) -> float:
        return sum(leg.length_m for leg in self.legs)

    def bbox(self, buffer_m: float):
        """(min_e, min_n, max_e, max_n) koos puhvriga."""
        e, n, _ = self.polyline()
        return (
            float(e.min() - buffer_m),
            float(n.min() - buffer_m),
            float(e.max() + buffer_m),
            float(n.max() + buffer_m),
        )

    def summary(self) -> list[tuple[str, str, float]]:
        """Järjestikused sama nimega lõigud kokku: [(nimi, kate, pikkus)]."""
        out: list[list] = []
        for leg in self.legs:
            if out and out[-1][0] == leg.name and out[-1][1] == leg.surface:
                out[-1][2] += leg.length_m
            else:
                out.append([leg.name, leg.surface, leg.length_m])
        return [tuple(x) for x in out]


def load_osm_ways(path: Path) -> dict[int, dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(w["id"]): w for w in data["ways"]}


def build_route(config: dict, osm_ways: dict[int, dict]) -> Route:
    legs: list[Leg] = []
    warnings: list[str] = []

    for spec in config["legs"]:
        wid = int(spec["way"])
        if wid not in osm_ways:
            raise KeyError(f"OSM way {wid} puudub andmefailist")
        way = osm_ways[wid]
        nodes = [int(x) for x in way["nodes"]]
        geom = np.asarray(way["geom"], dtype=np.float64)  # [lon, lat]
        a, b = int(spec["from"]), int(spec["to"])
        if a not in nodes or b not in nodes:
            raise ValueError(f"Way {wid}: sõlm {a} või {b} ei ole selle way peal")
        ia, ib = nodes.index(a), nodes.index(b)
        if ia == ib:
            raise ValueError(f"Way {wid}: from ja to on sama sõlm")
        if ia < ib:
            sl = slice(ia, ib + 1)
            sel_nodes, sel_geom = nodes[sl], geom[sl]
            forward = True
        else:
            sel_nodes = nodes[ib : ia + 1][::-1]
            sel_geom = geom[ib : ia + 1][::-1]
            forward = False

        tags = way.get("tags", {})
        oneway = tags.get("oneway", "no")
        against = (oneway in ("yes", "true", "1") and not forward) or (oneway == "-1" and forward)
        if against:
            warnings.append(
                f"{spec.get('name', tags.get('name'))} (way {wid}) sõidetakse vastu "
                "ühesuunalist liiklust."
            )
        hw = tags.get("highway", "")
        if hw in ("pedestrian", "footway", "path", "steps", "cycleway"):
            warnings.append(f"Way {wid} on highway={hw}: autoga ei sõideta.")

        e, n = wgs84_to_lest(sel_geom[:, 0], sel_geom[:, 1])
        legs.append(
            Leg(
                way=wid,
                name=spec.get("name", tags.get("name", str(wid))),
                surface=spec.get("surface", "ASPHALT").upper(),
                width_m=float(spec.get("width_m", 6.0)),
                node_ids=sel_nodes,
                e=np.asarray(e, dtype=np.float64),
                n=np.asarray(n, dtype=np.float64),
                against_oneway=against,
            )
        )

    for prev, nxt in zip(legs, legs[1:]):
        if prev.node_ids[-1] != nxt.node_ids[0]:
            raise ValueError(
                f"Lõigud ei ühendu: way {prev.way} lõpeb sõlmes {prev.node_ids[-1]}, "
                f"way {nxt.way} algab sõlmes {nxt.node_ids[0]}"
            )
    closed = bool(config.get("closed", False))
    if closed and legs[-1].node_ids[-1] != legs[0].node_ids[0]:
        raise ValueError("Trass on märgitud suletuks, aga viimane sõlm ei ole esimene sõlm")

    return Route(name=config.get("name", "route"), closed=closed, legs=legs, warnings=warnings)


def fetch_osm_ways(way_ids: list[int], out_path: Path, timeout: int = 90) -> None:
    """Laeb way'd Overpassist (geomeetria + sõlmed) ja salvestab JSON-ina."""
    query = f"[out:json][timeout:{timeout}];way(id:{','.join(map(str, way_ids))});out body geom;"
    body = urllib.parse.urlencode({"data": query}).encode()
    req = urllib.request.Request(
        OVERPASS_URL,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded", "User-Agent": "rakvere-simulaator/0.1"},
    )
    with urllib.request.urlopen(req, timeout=timeout + 30) as r:
        data = json.loads(r.read().decode("utf-8"))
    ways = [
        {
            "id": el["id"],
            "tags": el.get("tags", {}),
            "nodes": el["nodes"],
            "geom": [[p["lon"], p["lat"]] for p in el["geometry"]],
        }
        for el in data["elements"]
        if el["type"] == "way"
    ]
    out = {
        "source": "OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright), Overpass API",
        "ts": data.get("osm3s", {}).get("timestamp_osm_base"),
        "ways": ways,
    }
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
