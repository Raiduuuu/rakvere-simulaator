"""Viska välja kõige udusemad kaadrid (Laplace'i dispersioon), iga alamkausta sees eraldi.

    python filter_blurry.py <images-kaust> --drop 0.15

Välja visatud failid liigutatakse kausta <images-kaust>_udune/ (mitte ei kustutata).
"""
from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def sharpness(path: Path) -> float:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    h, w = img.shape
    s = 1000.0 / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("images", type=Path)
    ap.add_argument("--drop", type=float, default=0.15)
    a = ap.parse_args(argv)
    if a.drop <= 0:
        return
    groups: dict[Path, list[Path]] = defaultdict(list)
    for p in sorted(a.images.rglob("*")):
        if p.suffix.lower() in EXT:
            groups[p.parent].append(p)
    trash = a.images.parent / (a.images.name + "_udune")
    total = moved = 0
    for folder, files in groups.items():
        total += len(files)
        if len(files) < 20:  # väikesest komplektist (käsitsi fotod) ei viska midagi
            continue
        scored = sorted(files, key=sharpness)
        for p in scored[: int(len(files) * a.drop)]:
            dst = trash / p.relative_to(a.images)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dst))
            moved += 1
    print(f"[udusus] {moved}/{total} kaadrit välja ({trash.name}/)")


if __name__ == "__main__":
    main()
