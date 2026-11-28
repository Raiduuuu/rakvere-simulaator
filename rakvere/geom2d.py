"""2D abifunktsioonid ilma raskete sõltuvusteta (kasutab ka Blenderi headless skriptid).

untangle(): kitsas kurvis keerdub keskjoonest nihutatud joon siseküljel silmuseks
("pääsukesesaba"). Seal liigub nihkejoon sõidusuunale vastu ja kõnnitee, äärekivi ning
nähtamatu põrkesein lähevad tee peale risti -> auto jääb nurka kinni. Silmus lõigatakse
ära: silmuse punktid pannakse nihkejoone iselõikumispunkti (sisenurk muutub teravaks
nurgaks, nagu päris kõnnitee nurgal).
"""
from __future__ import annotations

import numpy as np


def _seg_intersect(p, p2, q, q2):
    """Lõikude p-p2 ja q-q2 lõikepunkti parameetrid (t, u) või None."""
    r = p2 - p
    s = q2 - q
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return None
    qp = q - p
    t = (qp[0] * s[1] - qp[1] * s[0]) / den
    u = (qp[0] * r[1] - qp[1] * r[0]) / den
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return t, u
    return None


def fold_clusters(bad: np.ndarray, gap: int = 2) -> list[tuple[int, int]]:
    """Järjestikused tõesed indeksid vahemikeks [a, b]."""
    idx = np.flatnonzero(bad)
    out: list[list[int]] = []
    for i in idx:
        if out and i - out[-1][1] <= gap:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return [(a, b) for a, b in out]


def untangle(pts: np.ndarray, tangent: np.ndarray, closed: bool, window: int = 30) -> tuple[np.ndarray, int]:
    """Eemalda nihkejoone silmused.

    pts: (N, D), veerud 0-1 = x, y; ülejäänud (nt z, UV) interpoleeritakse lõikepunktis.
    tangent: (N, 2) keskjoone suund (sõidusuund) igas jaamas.
    Tagastab (parandatud koopia, eemaldatud silmuste arv).
    """
    P = np.array(pts, dtype=float, copy=True)
    N = len(P)
    if N < 4:
        return P, 0
    nxt = (np.arange(N) + 1) % N if closed else np.minimum(np.arange(N) + 1, N - 1)
    along = ((P[nxt, :2] - P[:, :2]) * tangent[:, :2]).sum(axis=1)
    bad = along <= 0
    if not closed:
        bad[-1] = False
    fixed = 0
    for a, b in fold_clusters(bad):
        best = None
        for i in range(a - 1, a - window - 1, -1):  # silmuse eelne lõik
            if not closed and i < 0:
                break
            for k in range(b + 1, b + window + 1):  # silmuse järgne lõik
                if not closed and k + 1 > N - 1:
                    break
                if k - i < 2 or (best is not None and k - i >= best[1] - best[0]):
                    continue
                i0, i1, k0, k1 = i % N, (i + 1) % N, k % N, (k + 1) % N
                hit = _seg_intersect(P[i0, :2], P[i1, :2], P[k0, :2], P[k1, :2])
                if hit is not None:
                    best = (i, k, hit[0])
        if best is None:
            # lõikepunkti ei leitud (nt avatud joone otsas): suru tagasi liikuvad punktid ühte
            for j in range(a + 1, b + 2):
                jj = j % N
                if not closed and jj > N - 1:
                    break
                P[jj] = P[a % N]
            fixed += 1
            continue
        i, k, t = best
        i0, i1 = i % N, (i + 1) % N
        X = P[i0] + t * (P[i1] - P[i0])
        for j in range(i + 1, k + 1):
            P[j % N] = X
        fixed += 1
    return P, fixed
