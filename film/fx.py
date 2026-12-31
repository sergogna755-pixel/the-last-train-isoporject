"""Small, motivated atmosphere: dust in lamp light, a drip, lamp halo, hanging rods and a loose cable, a newspaper in the train's wind."""
import numpy as np
from .mats import H
from .palette import FAM
def _px(F, p): u, v = F.V.project(p); return int(np.floor(u)), int(np.floor(v))
def _ok(F, i, j, z): return 0 <= i < F.V.W and 0 <= j < F.V.H and (6 - z) < F.t[j, i] + .02
def dust(F, t, c, r, n, seed, wind=0., gain=1.5):
    """motes drift slowly inside a lamp cone centred c, radius r"""
    for k in range(n):
        a = H(np.arange(8), k, seed); sp = .03 + .05 * a[3]; ph = a[4] * 6.28
        x = (a[0] * 2 * r[0] + t * (sp * (a[5] - .5) * 2 + wind * -1.2) + .06 * np.sin(t * .9 + ph)) % (2 * r[0]) - r[0]; y = (a[1] * 2 * r[1] + t * sp * (a[6] - .5) + .05 * np.sin(t * .7 + ph * 2)) % (2 * r[1]) - r[1]
        z = (a[2] * r[2] - t * sp * .35 + .04 * np.sin(t * 1.1 + ph)) % r[2]; p = np.array([c[0] + x * (.35 + .65 * (1 - z / r[2])), c[1] + y * (.35 + .65 * (1 - z / r[2])), .1 + z]); i, j = _px(F, p)
        tw = .5 + .5 * np.sin(t * (1.1 + a[7]) + ph)
        if tw > .28 and _ok(F, i, j, p[2]) and F.id[j, i] < 100000 and not F.em[j, i]: F.lvl[j, i] = min(6.2, F.lvl[j, i] + gain * tw + .3)
def halo(F, a, b, hue, I, rad=4.2):
    """tight stepped halo around a tube, 3-4 px, no bloom"""
    V = F.V; A, B = V.project(np.array([a, b], float)); jj, ii = np.mgrid[0:V.H, 0:V.W]; P = np.stack([ii + .5, jj + .5], -1); d = B - A; L2 = d @ d + 1e-6; u = np.clip(((P - A) @ d) / L2, 0, 1); q = np.hypot(*(P - A - u[..., None] * d).transpose(2, 0, 1))
    add = np.clip((rad - q) / rad, 0, 1) * 1.7 * I; m = (add > .05) & ~F.em & (F.id < 100000); F.lvl[m] += add[m]; F.hue[m & (add > .5)] = hue
def line3(F, pts, lvl, fam='steel', fade=None, hue=0):
    prev = None
    for n, p in enumerate(pts):
        i, j = _px(F, p)
        if prev is None: prev = (i, j, p); 
        st = max(abs(i - prev[0]), abs(j - prev[1]), 1)
        for s in range(st + 1):
            x = int(round(prev[0] + (i - prev[0]) * s / st)); y = int(round(prev[1] + (j - prev[1]) * s / st)); z = prev[2][2] + (p[2] - prev[2][2]) * s / st
            if not _ok(F, x, y, z): continue
            if fade is not None and F.bay[y, x] > fade(z): continue
            F.lvl[y, x] = lvl; F.fam[y, x] = FAM[fam]; F.hue[y, x] = hue; F.id[y, x] = -2
        prev = (i, j, p)
def rods(F, lamps, LZ):
    for (x, y) in lamps:
        for s in (-.6, .6): line3(F, [(x + s, y + .05, LZ + .12), (x + s, y + .05, LZ + 1.5)], 2.6, fade=lambda z: 1.25 - (z - LZ) * .95)
def cable(F, x, y, z0, z1, ang, n=9):
    P = [(x, y + np.sin(ang * (k / n) ** 1.3) * (z0 - z1) * k / n, z0 - (z0 - z1) * k / n) for k in range(n + 1)]; line3(F, P, 1.0, 'cloth')
def drip(F, t, x, y, t0, ztop=4.6):
    """one falling drop: accelerates, 1x2 px"""
    a = t - t0 + np.sqrt(2 * ztop / 9.8)
    if a < 0: return
    z = ztop - 4.9 * a * a
    if z < 0: return
    for dz in (0, .08):
        i, j = _px(F, (x, y, z + dz))
        if _ok(F, i, j, z + dz): F.lvl[j, i] = 5.6; F.fam[j, i] = FAM['glow']; F.hue[j, i] = 0
PAPER = [np.array(r, int) for r in ([[0, 1, 1, 1], [1, 1, 2, 1], [1, 2, 1, 0]], [[0, 0, 1, 0], [0, 1, 2, 0], [1, 1, 0, 0]], [[1, 1, 1, 0], [0, 2, 1, 1], [0, 0, 1, 1]])]
def paper(F, x, y, z, k):
    s = PAPER[k % 3]; i0, j0 = _px(F, (x, y, z)); e = 1 if F.V.K < 16 else 2
    s = np.repeat(np.repeat(s, e, 0), e, 1)
    for (j, i), v in np.ndenumerate(s):
        a, b = i0 + i, j0 + j - s.shape[0]
        if v and _ok(F, a, b, z + .05): F.lvl[b, a] = max(1.6, F.lvl[b, a] + (1.9 if v == 1 else 2.7)); F.fam[b, a] = FAM['cream']; F.id[b, a] = -2
    if z > .06:
        i, j = _px(F, (x, y, 0));
        for d in range(-1, 2):
            if _ok(F, i + d + 1, j, 0): F.lvl[j, i + d + 1] -= 1.
