"""Puud LiDAR-ist: võrade kõrgusmudel (CHM) -> puulatvade asukohad -> trees_local.csv.

Punktid, mis ei ole maapind, hoone ega müra (ASPRS 2, 6, 7, 9, 17, 18), ja mis on DTM-ist
vähemalt ``min_height`` kõrgemal, kantakse 1 m ruudustikku (max kõrgus maapinnast).
Silutud CHM-i lokaalsed maksimumid (aken ``window_m``) on puulatvad. Võra raadius
hinnatakse kaugusest, kus CHM langeb alla poole latva kõrgusest (8 suunda).

Väljund: x, y, z (maapind, lokaalne), h (puu kõrgus), r (võra raadius) meetrites.
"""
from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np
from scipy import ndimage

from .coords import Origin, detect_axis_swap

NOT_VEG = (2, 6, 7, 9, 17, 18)


def canopy_height(paths, bbox, ground, res: float = 1.0, min_height: float = 2.0,
                  chunk_size: int = 2_000_000) -> np.ndarray:
    """CHM ruudustik [ny, nx] (rida 0 = lõunaserv), lahter = max kõrgus maapinnast."""
    min_e, min_n, max_e, max_n = bbox
    nx = int(np.ceil((max_e - min_e) / res))
    ny = int(np.ceil((max_n - min_n) / res))
    chm = np.zeros(ny * nx, dtype=np.float32)
    for p in paths:
        with laspy.open(p) as reader:
            h = reader.header
            cx = np.array([(h.mins[0] + h.maxs[0]) / 2])
            cy = np.array([(h.mins[1] + h.maxs[1]) / 2])
            swapped = detect_axis_swap(cx, cy)
            for chunk in reader.chunk_iterator(chunk_size):
                x = np.asarray(chunk.x, dtype=np.float64)
                y = np.asarray(chunk.y, dtype=np.float64)
                if swapped:
                    x, y = y, x
                cls = np.asarray(chunk.classification)
                m = (x >= min_e) & (x < max_e) & (y >= min_n) & (y < max_n) & ~np.isin(cls, NOT_VEG)
                if not m.any():
                    continue
                x, y = x[m], y[m]
                hag = np.asarray(chunk.z, dtype=np.float64)[m] - ground(x, y)
                k = (hag >= min_height) & (hag < 45.0)
                if not k.any():
                    continue
                ix = ((x[k] - min_e) / res).astype(np.int64)
                iy = ((y[k] - min_n) / res).astype(np.int64)
                np.maximum.at(chm, iy * nx + ix, hag[k].astype(np.float32))
    return chm.reshape(ny, nx)


def find_trees(chm: np.ndarray, res: float = 1.0, min_tree: float = 4.0, window_m: float = 5.0,
               sigma: float = 1.0) -> list[tuple[int, int, float, float]]:
    """(rida, veerg, kõrgus, raadius) iga leitud puulatva kohta."""
    s = ndimage.gaussian_filter(chm, sigma / res)
    w = max(3, int(round(window_m / res)) | 1)
    peaks = (s == ndimage.maximum_filter(s, size=w)) & (s >= min_tree)
    rows, cols = np.nonzero(peaks)
    out = []
    dirs = [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    for r, c in zip(rows, cols):
        h = float(chm[r, c]) or float(s[r, c])
        radii = []
        for dx, dy in dirs:
            d = 1
            while d * res < 10:
                rr, cc = int(round(r + dy * d)), int(round(c + dx * d))
                if not (0 <= rr < chm.shape[0] and 0 <= cc < chm.shape[1]) or s[rr, cc] < 0.5 * h:
                    break
                d += 1
            radii.append(d * res)
        rad = float(np.clip(np.median(radii), 1.2, 8.0))
        out.append((int(r), int(c), h, rad))
    return out


def export_trees(lidar_paths, bbox, origin: Origin, ground, out_csv: Path, res: float = 1.0) -> int:
    """Kirjutab trees_local.csv. ``ground(e, n)`` annab maapinna kõrguse (EH2000)."""
    paths = [Path(p) for p in lidar_paths]
    if not paths:
        print("[PUUD] LiDAR lehti pole, jätan vahele")
        return 0
    chm = canopy_height(paths, bbox, ground, res)
    trees = find_trees(chm, res)
    min_e, min_n = bbox[0], bbox[1]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="\n") as f:
        f.write("x,y,z,h,r\n")
        for r, c, h, rad in trees:
            e = min_e + (c + 0.5) * res
            n = min_n + (r + 0.5) * res
            g = float(ground(np.array([e]), np.array([n]))[0])
            x, y, z = origin.to_local(np.array([e]), np.array([n]), np.array([g]))
            f.write(f"{float(x[0]):.2f},{float(y[0]):.2f},{float(z[0]):.2f},{h:.2f},{rad:.2f}\n")
    print(f"[PUUD] {len(trees)} puud -> {out_csv.name} (CHM {chm.shape[1]}x{chm.shape[0]} @ {res} m)")
    return len(trees)
