"""LiDAR: mitme .laz kaardilehe lõikamine ja nihutamine lokaalsesse raami.

Väljund:
* ``*_local.laz`` – nihutatud punktipilv (1 mm skaala, offset 0) CloudCompare'i jaoks
* ``*_local.ply`` – float32 binaarne PLY Blenderi viitekihiks
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import laspy
import numpy as np

from .coords import Origin, detect_axis_swap

GROUND_CLASS = 2  # ASPRS


def _tile_intersects(header, bbox, swapped: bool) -> bool:
    mins, maxs = header.mins, header.maxs
    if swapped:
        mins, maxs = mins[[1, 0, 2]], maxs[[1, 0, 2]]
    min_e, min_n, max_e, max_n = bbox
    return not (maxs[0] < min_e or mins[0] > max_e or maxs[1] < min_n or mins[1] > max_n)


def process_laz_tiles(
    paths: list[Path],
    origin: Origin,
    bbox,
    out_dir: Path,
    ground_only: bool = True,
    chunk_size: int = 2_000_000,
    ply_every: int = 1,
) -> int:
    """Töötleb kõik lehed üheks lokaalseks pilveks. Tagastab punktide arvu."""
    paths = [Path(p) for p in paths]
    if not paths:
        print("[LAZ] Lehti ei leitud, jätan vahele")
        return 0
    stem = "lidar_ground_local" if ground_only else "lidar_all_local"
    out_laz = out_dir / f"{stem}.laz"
    out_ply = out_dir / f"{stem}.ply"
    out_dir.mkdir(parents=True, exist_ok=True)
    min_e, min_n, max_e, max_n = bbox

    # Väljundi päis esimese lehe punktiformaadi järgi
    with laspy.open(paths[0]) as r0:
        point_format = r0.header.point_format
        version = r0.header.version
    header = laspy.LasHeader(point_format=point_format, version=version)
    header.offsets = np.zeros(3)
    header.scales = np.full(3, 0.001)
    copy_dims = [d for d in ("intensity", "return_number", "number_of_returns", "red", "green", "blue")
                 if d in point_format.dimension_names]

    total = 0
    ply_count = 0
    with tempfile.TemporaryFile() as ply_tmp, laspy.open(out_laz, mode="w", header=header) as writer:
        for p in paths:
            with laspy.open(p) as reader:
                h = reader.header
                # teljejärjekord otsustatakse lehe päise keskpunkti järgi
                cx = np.array([(h.mins[0] + h.maxs[0]) / 2])
                cy = np.array([(h.mins[1] + h.maxs[1]) / 2])
                swapped = detect_axis_swap(cx, cy)
                if not _tile_intersects(h, bbox, swapped):
                    print(f"[LAZ] {p.name}: väljaspool ala, jätan vahele")
                    continue
                kept_tile = 0
                for chunk in reader.chunk_iterator(chunk_size):
                    x = np.asarray(chunk.x, dtype=np.float64)
                    y = np.asarray(chunk.y, dtype=np.float64)
                    z = np.asarray(chunk.z, dtype=np.float64)
                    if swapped:
                        x, y = y, x
                    m = (x >= min_e) & (x <= max_e) & (y >= min_n) & (y <= max_n)
                    if ground_only:
                        m &= np.asarray(chunk.classification) == GROUND_CLASS
                    cnt = int(m.sum())
                    if cnt == 0:
                        continue
                    lx, ly, lz = origin.to_local(x[m], y[m], z[m])
                    rec = laspy.ScaleAwarePointRecord.zeros(cnt, header=header)
                    rec.x, rec.y, rec.z = lx, ly, lz
                    rec.classification = np.asarray(chunk.classification)[m]
                    for d in copy_dims:
                        if d in chunk.point_format.dimension_names:
                            rec[d] = np.asarray(chunk[d])[m]
                    writer.write_points(rec)

                    sel = slice(None, None, ply_every)
                    arr = np.empty(len(lx[sel]), dtype="<f4,<f4,<f4")
                    arr["f0"], arr["f1"], arr["f2"] = lx[sel], ly[sel], lz[sel]
                    ply_tmp.write(arr.tobytes())
                    ply_count += len(arr)
                    total += cnt
                    kept_tile += cnt
                print(f"[LAZ] {p.name}: {kept_tile:,} punkti" + (" (teljed vahetatud)" if swapped else ""))

        ply_tmp.seek(0)
        with open(out_ply, "wb") as f:
            f.write(
                (
                    "ply\nformat binary_little_endian 1.0\n"
                    f"element vertex {ply_count}\n"
                    "property float x\nproperty float y\nproperty float z\nend_header\n"
                ).encode("ascii")
            )
            while True:
                buf = ply_tmp.read(1 << 24)
                if not buf:
                    break
                f.write(buf)
    print(f"[LAZ] Kokku {total:,} punkti -> {out_laz.name}; PLY {ply_count:,} punkti")
    return total


def read_ply_xyz(path: Path) -> np.ndarray:
    """Lihtne lugeja meie enda kirjutatud PLY jaoks (testid, kontroll)."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    return np.frombuffer(data[end:], dtype="<f4").reshape(-1, 3)
