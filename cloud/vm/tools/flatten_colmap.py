"""Tee COLMAP undistort-väljund 2DGS-ile sobivaks: lamedad pildinimed.

2DGS (nagu 3DGS) avab pildi kui images/<basename>, alamkaustad kaovad. Video-kaadrid ja
360° vaated on alamkaustades ja nende basename'id kordavad (f_00001.jpg), seega nimetame
"kaust/f_00001.jpg" -> "kaust__f_00001.jpg" nii failides kui mudelis (sparse/0, tekstivorming).

    python flatten_colmap.py <dense-kaust>     (eeldab, et sparse/0 on juba TXT kujul)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path


def flat(name: str) -> str:
    return name.replace("\\", "/").replace("/", "__")


def main(argv=None) -> None:
    dense = Path((argv or sys.argv[1:])[0])
    images_txt = dense / "sparse" / "0" / "images.txt"
    lines = images_txt.read_text(encoding="utf-8").splitlines()
    out, renamed, data_line = [], 0, 0
    for line in lines:
        if line.startswith("#") or not line.strip() and data_line % 2 == 0:
            out.append(line)
            continue
        if data_line % 2 == 0:  # IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
            parts = line.split(" ", 9)
            old = parts[9]
            new = flat(old)
            if new != old:
                src, dst = dense / "images" / old, dense / "images" / new
                if dst.exists():
                    raise SystemExit(f"nimekonflikt: {new}")
                shutil.move(str(src), str(dst))
                renamed += 1
            parts[9] = new
            line = " ".join(parts)
        out.append(line)
        data_line += 1
    images_txt.write_text("\n".join(out) + "\n", encoding="utf-8")
    for d in sorted((dense / "images").rglob("*"), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    print(f"[flatten] {renamed} pilti ümber nimetatud")


if __name__ == "__main__":
    main()
