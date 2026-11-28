"""Tänavainventar ja teemärgistuse lähteandmed OSM-ist (Overpass) -> out/osm_objektid_local.json.

Päritakse ala piirkastist (trass + puhver) punktobjektid:
  highway = street_lamp | traffic_signals | crossing | stop | give_way
  traffic_sign = *              (sh kiirusepiirangud)
  amenity = bench | waste_basket | bicycle_parking
ja jooned:
  highway = footway/path + footway = crossing   (ülekäigurajad)
  barrier = fence | wall | hedge                 (piirded ja aiad)

Toores Overpassi vastus salvestatakse data/osm/objektid.json (ODbL), lokaalsed
koordinaadid out/osm_objektid_local.json: {"points": [{x, y, kind, tags}], "lines": [{xy, kind, tags}]}.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

from .coords import Origin, lest_to_wgs84, wgs84_to_lest
from .route import OVERPASS_URL

POINT_KINDS = {
    ("highway", "street_lamp"): "lamp",
    ("highway", "traffic_signals"): "signals",
    ("highway", "crossing"): "crossing",
    ("highway", "stop"): "stop",
    ("highway", "give_way"): "give_way",
    ("amenity", "bench"): "bench",
    ("amenity", "waste_basket"): "bin",
    ("amenity", "bicycle_parking"): "bike",
}
LINE_KINDS = {"fence": "fence", "wall": "wall", "hedge": "hedge"}


def overpass_query(bbox_wgs: tuple[float, float, float, float], timeout: int = 90) -> str:
    s, w, n, e = bbox_wgs
    b = f"({s:.6f},{w:.6f},{n:.6f},{e:.6f})"
    return (
        f"[out:json][timeout:{timeout}];("
        f'node["highway"~"^(street_lamp|traffic_signals|crossing|stop|give_way)$"]{b};'
        f'node["traffic_sign"]{b};'
        f'node["amenity"~"^(bench|waste_basket|bicycle_parking)$"]{b};'
        f'way["footway"="crossing"]{b};'
        f'way["barrier"~"^(fence|wall|hedge)$"]{b};'
        ");out body geom;"
    )


def bbox_to_wgs(bbox) -> tuple[float, float, float, float]:
    """(min_e, min_n, max_e, max_n) EPSG:3301 -> (lõuna, lääs, põhi, ida) WGS84."""
    min_e, min_n, max_e, max_n = bbox
    lons, lats = lest_to_wgs84([min_e, max_e, min_e, max_e], [min_n, min_n, max_n, max_n])
    return float(min(lats)), float(min(lons)), float(max(lats)), float(max(lons))


# peaserver on vahel üle koormatud -> proovi järjest peeglitega
OVERPASS_MIRRORS = (OVERPASS_URL, "https://overpass.kumi.systems/api/interpreter",
                    "https://overpass.private.coffee/api/interpreter")


def fetch(bbox, out_path: Path, timeout: int = 90, urls=OVERPASS_MIRRORS) -> dict:
    q = overpass_query(bbox_to_wgs(bbox), timeout)
    body = urllib.parse.urlencode({"data": q}).encode()
    data, errors = None, []
    for url in urls:
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/x-www-form-urlencoded", "User-Agent": "rakvere-simulaator/0.1"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout + 30) as r:
                data = json.loads(r.read().decode("utf-8"))
            break
        except (OSError, ValueError) as e:  # URLError/HTTPError/timeout on OSError
            errors.append(f"{url}: {e}")
            print(f"[OSM] {url} ei vastanud ({e}), proovin järgmist")
    if data is None:
        raise RuntimeError("Overpass ei vastanud: " + "; ".join(errors))
    data["source"] = "OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright), Overpass API"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    return data


def point_kind(tags: dict) -> str | None:
    for (k, v), kind in POINT_KINDS.items():
        if tags.get(k) == v:
            return kind
    if "traffic_sign" in tags or "maxspeed" in tags:
        return "sign"
    return None


def to_local(data: dict, origin: Origin) -> dict:
    points, lines = [], []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if el["type"] == "node":
            kind = point_kind(tags)
            if kind is None:
                continue
            e, n = wgs84_to_lest([el["lon"]], [el["lat"]])
            x, y = origin.to_local(e, n)
            points.append({"x": round(float(x[0]), 2), "y": round(float(y[0]), 2), "kind": kind, "tags": tags})
        elif el["type"] == "way" and el.get("geometry"):
            if tags.get("footway") == "crossing":
                kind = "crossing"
            else:
                kind = LINE_KINDS.get(tags.get("barrier", ""))
            if kind is None:
                continue
            g = el["geometry"]
            e, n = wgs84_to_lest([p["lon"] for p in g], [p["lat"] for p in g])
            x, y = origin.to_local(e, n)
            lines.append({"xy": [[round(float(a), 2), round(float(b), 2)] for a, b in zip(x, y)],
                          "kind": kind, "tags": tags})
    return {"source": data.get("source", "OpenStreetMap contributors, ODbL 1.0"), "points": points, "lines": lines}


def export(raw_path: Path, origin: Origin, out_json: Path) -> dict:
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    loc = to_local(data, origin)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(loc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    kinds: dict[str, int] = {}
    for p in loc["points"] + loc["lines"]:
        kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
    print(f"[OSM] objektid -> {out_json.name}: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    return loc
