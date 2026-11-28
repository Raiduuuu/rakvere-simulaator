"""Käsurida: ``python -m rakvere <käsk>``.

Käsud (tavaliselt selles järjekorras):

  route     trass OSM-ist, ala piirid, origin.json (lukustatakse)
  prepare   MaRu lehed raw/ alt -> out/ (DTM, orto, LiDAR, LOD2, puud LiDAR-ist)
  ribbon    teelint DTM-i põhjal
  all       kõik ülaltoodu
  osm-fetch värskenda data/osm/route_ways.json Overpassist
  osm-objects tänavainventar ja ülekäigurajad Overpassist (data/osm/objektid.json -> out/osm_objektid_local.json)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import lidar, lod2, osm_features, rasters, ribbon, trees
from .coords import Origin, load_origin, origin_from_points, save_origin_once
from .route import Route, build_route, fetch_osm_ways, load_osm_ways

ROOT = Path(__file__).resolve().parent.parent


class Project:
    def __init__(self, root: Path, config_path: Path | None = None):
        self.root = Path(root)
        self.config_path = config_path or self.root / "config" / "route.json"
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.raw = self.root / "raw"
        self.out = self.root / "out"
        self.origin_path = self.root / "origin.json"

    def route(self) -> Route:
        return build_route(self.config, load_osm_ways(self.root / self.config["osm_file"]))

    def bbox(self, route: Route | None = None):
        return (route or self.route()).bbox(float(self.config.get("buffer_m", 150.0)))

    def origin(self, route: Route | None = None) -> Origin:
        if self.origin_path.exists():
            return load_origin(self.origin_path)
        route = route or self.route()
        e, n, _ = route.polyline()
        o = origin_from_points(e, n, z0=float(self.config.get("z0_elevation", 80.0)),
                               snap_m=float(self.config.get("origin_snap_m", 10.0)))
        return save_origin_once(o, self.origin_path)

    def tiles(self, sub: str, patterns: tuple[str, ...]) -> list[Path]:
        d = self.raw / sub
        out: list[Path] = []
        for pat in patterns:
            out += sorted(d.glob(pat))
        return out


# -----------------------------------------------------------------------------
def cmd_route(prj: Project) -> None:
    r = prj.route()
    o = prj.origin(r)
    bb = prj.bbox(r)
    prj.out.mkdir(parents=True, exist_ok=True)
    e, n, _ = r.polyline()
    coords = [[float(a), float(b)] for a, b in zip(e, n)]
    if r.closed:
        coords.append(coords[0])
    gj = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3301"}},
        "features": [{"type": "Feature", "properties": {"name": r.name}, "geometry": {"type": "LineString", "coordinates": coords}}],
    }
    (prj.out / "route_centerline_3301.geojson").write_text(json.dumps(gj), encoding="utf-8")
    (prj.out / "bbox_3301.json").write_text(json.dumps({"min_e": bb[0], "min_n": bb[1], "max_e": bb[2], "max_n": bb[3]}, indent=2), encoding="utf-8")

    print(f"\nTrass: {r.name}  ({'suletud ring' if r.closed else 'avatud'})  {r.length_m:,.0f} m")
    for name, surf, L in r.summary():
        print(f"  {name:<12} {surf:<8} {L:7.1f} m")
    print(f"Nullpunkt: E={o.x0_easting:.1f} N={o.y0_northing:.1f} Z={o.z0_elevation:.1f}")
    print(f"Ala (+{prj.config.get('buffer_m', 150)} m puhver): E {bb[0]:.0f}..{bb[2]:.0f}, N {bb[1]:.0f}..{bb[3]:.0f} "
          f"({bb[2] - bb[0]:.0f} x {bb[3] - bb[1]:.0f} m)")
    for w in r.warnings:
        print(f"  HOIATUS: {w}")


def cmd_prepare(prj: Project, dtm_res: float = 1.0, dtm_stride: int = 1, ply_every: int = 1,
                ortho_max_px: int = 8192) -> None:
    r = prj.route()
    o = prj.origin(r)
    bb = prj.bbox(r)
    out = prj.out
    out.mkdir(parents=True, exist_ok=True)

    dtm_tiles = prj.tiles("dtm", ("*.tif", "*.tiff", "*.TIF"))
    dtm = rasters.merge_clip(dtm_tiles, bb, out / "dtm_clip_3301.tif", resolution=dtm_res) if dtm_tiles else None
    if not dtm:
        print("[DTM] raw/dtm/ on tühi, jätan vahele")

    ortho_tiles = prj.tiles("orto", ("*.tif", "*.tiff", "*.TIF", "*.jp2"))
    uv_bounds = None
    tex = None
    if ortho_tiles:
        ortho = rasters.merge_clip(ortho_tiles, bb, out / "orto_clip_3301.tif")
        uv_bounds = rasters.export_ortho_png(ortho, out / "orto_clip.png", max_px=ortho_max_px)
        tex = "orto_clip.png"
    else:
        print("[ORTO] raw/orto/ on tühi, jätan vahele")

    if dtm:
        rasters.export_dtm_obj(dtm, o, out / "dtm_local.obj", stride=dtm_stride, uv_bounds=uv_bounds, texture_name=tex)

    laz = prj.tiles("lidar", ("*.laz", "*.las"))
    lidar.process_laz_tiles(laz, o, bb, out, ground_only=True, ply_every=ply_every)
    if laz and dtm:
        trees.export_trees(laz, bb, o, rasters.HeightSampler(dtm), out / "trees_local.csv")

    gml = prj.tiles("lod2", ("*.gml", "*.xml"))
    objs = prj.tiles("lod2", ("*.obj",))
    if gml:
        lod2.process_citygml(gml, o, bb, out / "lod2_hooned_local.obj")
    elif objs:
        for p in objs:
            lod2.process_lod2_obj(p, o, bb, out / f"lod2_{p.stem}_local.obj")
    else:
        print("[LOD2] raw/lod2/ on tühi, jätan vahele")


def cmd_ribbon(prj: Project) -> ribbon.RibbonResult:
    r = prj.route()
    o = prj.origin(r)
    dtm_path = prj.out / "dtm_clip_3301.tif"
    if not dtm_path.exists():
        raise SystemExit("out/dtm_clip_3301.tif puudub: käivita enne 'prepare' (DTM lehed kausta raw/dtm/)")
    hs = rasters.HeightSampler(dtm_path)

    def sampler(x, y):
        e, n = o.to_world(x, y)
        return hs(e, n) - o.z0_elevation

    e, n, k = r.polyline()
    x, y = o.to_local(e, n)
    params = ribbon.RibbonParams.from_dict(prj.config.get("ribbon"))
    cl = ribbon.build_centerline(x, y, k, r.legs, sampler, params, r.closed)
    res = ribbon.write_ribbon_obj(cl, params, prj.out / "teelint_local.obj")
    ribbon.write_centerline_csv(cl, prj.out / "teelint_keskjoon.csv")
    (prj.out / "teelint_stats.json").write_text(json.dumps(res.stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[TEELINT] " + json.dumps(res.stats, ensure_ascii=False))
    folds = ribbon.group_folds(res.fold_stations)
    if folds:
        print("[TEELINT] Sisekurvi voldid (õmble Blenderis käsitsi):")
        for a, b in folds:
            i = int(round(a / params.station_m)) % len(cl.s)
            print(f"   s={a:7.1f}..{b:7.1f} m  ({cl.name[i]})")
    return res


def cmd_osm_objects(prj: Project, refresh: bool = False) -> None:
    raw = prj.root / "data" / "osm" / "objektid.json"
    r = prj.route()
    if refresh or not raw.exists():
        osm_features.fetch(prj.bbox(r), raw)
        print(f"[OSM] Overpass -> {raw.relative_to(prj.root)}")
    osm_features.export(raw, prj.origin(r), prj.out / "osm_objektid_local.json")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="rakvere", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT, help="projekti juurkaust (vaikimisi repo)")
    ap.add_argument("--config", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("route")
    pp = sub.add_parser("prepare")
    pp.add_argument("--dtm-res", type=float, default=1.0, help="DTM resolutsioon meetrites (vaikimisi 1.0)")
    pp.add_argument("--dtm-stride", type=int, default=1)
    pp.add_argument("--ply-every", type=int, default=1, help="PLY-sse iga N-is punkt (Blenderi kergendus)")
    pp.add_argument("--ortho-max-px", type=int, default=8192)
    sub.add_parser("ribbon")
    pa = sub.add_parser("all")
    pa.add_argument("--dtm-res", type=float, default=1.0)
    sub.add_parser("osm-fetch")
    po = sub.add_parser("osm-objects")
    po.add_argument("--refresh", action="store_true", help="päri Overpassist uuesti")
    a = ap.parse_args(argv)

    prj = Project(a.root, a.config)
    if a.cmd == "route":
        cmd_route(prj)
    elif a.cmd == "prepare":
        cmd_prepare(prj, a.dtm_res, a.dtm_stride, a.ply_every, a.ortho_max_px)
    elif a.cmd == "ribbon":
        cmd_ribbon(prj)
    elif a.cmd == "all":
        cmd_route(prj)
        cmd_prepare(prj, a.dtm_res)
        cmd_ribbon(prj)
        if (prj.root / "data" / "osm" / "objektid.json").exists():
            cmd_osm_objects(prj)
    elif a.cmd == "osm-objects":
        cmd_osm_objects(prj, a.refresh)
    elif a.cmd == "osm-fetch":
        ids = sorted({int(leg["way"]) for leg in prj.config["legs"]})
        fetch_osm_ways(ids, prj.root / prj.config["osm_file"])
        print(f"Uuendatud {prj.config['osm_file']} ({len(ids)} way'd)")


if __name__ == "__main__":
    main()
