"""Material ids and their hand-authored pixel textures.
tex(mat): p = object-local position (n,3), f = face index, K = px per metre -> (level offset, family, flags dict)"""
import numpy as np
from .palette import FAM
NAMES = ('FLOOR EDGE TACT PFACE BED SLEEPER RAIL WALL CONC PIPE CABLE LBODY TUBE WLAMP BENCH VBODY VFRONT CAB CLOCK POSTER TUNNEL '
         'TSIDE TROOF TFRONT TDOOR GLASS HEAD TUNDER WHEEL IFLOOR IWALL SEAT POLE IDOOR ICEIL COL CUT PAPER BIN RUBBER ADV ROOFUNIT DARKBOX ITUBE GRATE '
         'SKIN HAIR COAT TROU SHOE COLLAR WATCH EYEW').split()
M = {n: i for i, n in enumerate(NAMES)}
SOLID = {}            # name -> (family, base level offset)
def H(ix, iy=0, s=0):
    ix = np.asarray(ix).astype(np.int64); iy = np.asarray(iy).astype(np.int64)
    h = (ix * 374761393 + iy * 668265263 + s * 1442695041) & 0xffffffff
    h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff; h = (h ^ (h >> 16)) & 0xffffffff
    return h / 4294967296.0
def vn(x, y, s=0):
    xi, yi = np.floor(x), np.floor(y); fx, fy = x - xi, y - yi; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)
    a, b, c, d = H(xi, yi, s), H(xi + 1, yi, s), H(xi, yi + 1, s), H(xi + 1, yi + 1, s)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
def fbm(x, y, s=0, o=3):
    v = 0; a = .5; t = 0
    for i in range(o): v = v + a * vn(x, y, s + i * 7); t += a; x, y, a = x * 2.03, y * 2.03, a * .5
    return v / t
def cl(v, lo=.40, hi=.62, a=.6, b=.5):
    """hard-edged clusters instead of gradients: noise never turns into dithering"""
    return np.where(v < lo, -a, np.where(v > hi, b, 0.))
def line(v, step, K, w=1.0, off=0.):
    """1-art-pixel line every `step` metres"""
    return np.mod(v - off, step) < w / K

# puddles on the platform: (x, y, rx, ry)
PUDDLES = [(-.72, -2.12, 1.0, .52), (3.3, -1.25, 1.05, .46), (-1.1, -4.15, .7, .42), (-3.9, -1.5, 1.0, .46), (5.6, -3.7, 1.0, .45), (-4.9, -4.3, 1.2, .6), (3.6, -3.75, .55, .3)]
def wet(x, y):
    """0 dry .. 1 damp .. 2 standing water"""
    d = np.full(x.shape, 9.0)
    n = (fbm(x * 2.6, y * 2.6, 40) - .5) * .9
    for px, py, rx, ry in PUDDLES: d = np.minimum(d, np.sqrt(((x - px) / rx) ** 2 + ((y - py) / ry) ** 2) + n)
    w = np.where(d < 1.0, 2, np.where((d < 1.42) | (fbm(x * .42, y * .55, 9) > .56), 1, 0))
    return np.where(y > -.52, np.minimum(w, 1), w)

def t_floor(p, f, K):
    x, y, z = p.T; n = len(x); L = np.zeros(n); fam = np.full(n, FAM['stone'])
    tx, ty = .5, .625; top = f == 5
    ix, iy = np.floor(x / tx), np.floor(y / ty)
    r = H(ix, iy, 3); L += np.where(r < .16, -.55, np.where(r > .86, .45, 0.))
    L += cl(fbm(x * .55, y * .55, 5), .38, .66, .6, .35)
    seam = line(x, tx, K) | line(y, ty, K); L[seam] -= .85
    # corner chips and cracks
    fx, fy = x - ix * tx, y - iy * ty
    chip = (H(ix, iy, 8) > .86) & (fx + fy < .24 + .1 * H(ix, iy, 9)); L[chip] -= 1.1
    cr = np.abs(fbm(x * 1.3, y * 1.3, 21, 2) - .5) < .55 / K * .55; L[cr & (fbm(x * .3, y * .3, 33) > .52)] -= 1.1
    st = fbm(x * 1.1, y * 1.6, 61); L[st > .68] -= .6
    side = ~top; L[side] = -1.2 - (np.mod(z[side], .28) < 1 / K) * .7
    return L, fam
def t_edge(p, f, K):
    x, y, z = p.T; L = np.full(len(x), .9); fam = np.full(len(x), FAM['stone']); L[line(x, 1.0, K)] -= 1.3; L += cl(fbm(x * 1.5, y * 4, 2), .4, .7, .5, .3)
    chip = fbm(x * 3.1, y * 3.1, 77) > .70; L[chip] -= 1.2; return L, fam
def t_tact(p, f, K):
    x, y, z = p.T; fam = np.full(len(x), FAM['yell']); L = np.full(len(x), .55)
    L[line(x, .5, K)] -= 1.0
    worn = fbm(x * 1.2, y * 3, 14); w = worn > .60; fam[w] = FAM['stone']; L[w] = 0; L += cl(worn, .0, .5, 0, -.5)
    bx = np.floor(x * K + 1e-3).astype(int); by = np.floor(y * 1.2 * K + 1e-3).astype(int)
    if K > 9: L[(bx % 3 == 1) & (by % 3 == 1) & ~w] += .8
    return L, fam
def t_bed(p, f, K):
    x, y, z = p.T; r = H(np.floor(x * 9), np.floor(y * 8), 4); L = np.where(r < .3, -.8, np.where(r > .8, .6, 0.)) - .3; fam = np.where(H(np.floor(x * 5), np.floor(y * 5), 5) > .82, FAM['rust'], FAM['stone'])
    ch = np.abs(y - 1.57) < .24; L[ch] = -1.3; return L, fam
def t_sleeper(p, f, K):
    x, y, z = p.T; L = cl(fbm(x * 2, y * 5, 3)) + np.where(f == 5, .35, -.6); return L, np.full(len(x), FAM['stone'])
def t_rail(p, f, K):
    n = len(p); L = np.where(f == 5, 2.0, -.6); fam = np.where(f == 5, FAM['steel'], FAM['rust']); return L, fam
def t_wall(p, f, K):
    x, y, z = p.T; n = len(x); u = np.where((f >> 1) == 1, x, y); fam = np.full(n, FAM['tile']); L = np.full(n, -.9)
    tx, tz = .4, .25; ix, iz = np.floor(u / tx), np.floor(z / tz)
    r = H(ix, iz, 11); L += np.where(r < .14, -.4, np.where(r > .88, .4, 0))
    seam = line(z, tz, K) | line(u + (iz % 2) * tx * .5, tx, K); L[seam] -= .65
    band = (z > 1.75) & (z < 2.25); fam[band] = FAM['body']; L[band] += .75
    miss = fbm(u * .9, z * 1.3, 31) > .64; conc = (z > 3.0) | (z < -.15) | miss
    fam[conc] = FAM['stone']; L[conc] = -.2 + cl(fbm(u[conc] * 1.6, z[conc] * 1.6, 17))
    L[(z > 3.0) & (z < 3.0 + 1 / K)] += .9; edge = miss & (fbm(u * .9, z * 1.3 + 1.3 / K, 31) <= .64); L[edge] -= .9
    streak = (vn(u * 2.3, z * .22, 51) > .72); L[streak] -= .7; L[z < .2] -= .5
    return L, fam
def t_conc(p, f, K):
    x, y, z = p.T; u = np.where((f >> 1) == 1, x, y); L = cl(fbm(u * 1.1, z * 1.1, 6)); L[line(z, 1.2, K, 1, .3)] -= .7; L[line(u, 1.6, K, 1, .5)] -= .7
    s = vn(u * 2.7, z * .25, 57) > .74; L[s] -= .8; fam = np.full(len(x), FAM['stone'])
    e = (f == 0) & (x > 8.5) & (x < 8.7) & (y > -.4)                                     # dressed stone ring around the tunnel mouth
    if e.any():
        dy = y - 1.62; dz = (z - 1.75) * 1.05; r = np.where(z > 1.75, np.hypot(dy, dz), np.abs(dy)); q = e & (r < 1.98); ang = np.where(z > 1.75, np.arctan2(dz, dy) * 1.8, z)
        L[q] = 1.15; L[q & (np.mod(ang, .42) < 1.3 / K)] = -.2; fam[q] = FAM['tile']; L[e & (r >= 1.98) & (r < 1.98 + 1.2 / K)] = -1.6
    return L, fam
def t_col(p, f, K):
    x, y, z = p.T; u = np.where((f >> 1) == 1, x, y); n = len(x); fam = np.full(n, FAM['tile']); L = np.where((f >> 1) == 0, -.95, -.15)
    L += cl(fbm(u * 1.5, z * 1.5, 66), .36, .7, .4, .3); L[line(z, .25, K) | line(u, .3, K)] -= .5
    b = (z > 1.55) & (z < 1.95); fam[b] = FAM['body']; L[b] += .7
    low = z < .3; fam[low] = FAM['stone']; L[low] -= .5; hi = z > 2.6; fam[hi] = FAM['stone']
    chip = fbm(u * 1.7, z * 1.7, 90) > .67; fam[chip] = FAM['stone']; L[chip] -= .5; return L, fam
def t_tside(p, f, K):
    x, y, z = p.T; n = len(x); fam = np.full(n, FAM['body']); L = np.zeros(n)
    c = (z > .52) & (z < .74); fam[c] = FAM['cream']; L[c] += -.35
    c2 = z > 2.19; fam[c2] = FAM['cream']; L[c2] += -.75
    L[line(z, .1, K) & (z < .5)] -= .30                                     # corrugation
    L[(z > .74) & (z < .74 + 1 / K)] -= .8; L[(z > 2.19) & (z < 2.19 + 1 / K)] -= .8
    d = fbm(x * .7, z * 1.2, 23); L -= np.where(d > .66, 1.0, np.where(d > .56, .5, 0))
    L[(z < .22) & (fbm(x * 2, z * 3, 29) > .45)] -= .7
    ru = fbm(x * 1.4, z * .8, 47) > .73; fam[ru & (z < .52)] = FAM['rust']
    seam = line(x, 4.1, K, 1, .3 + 1.32) | line(x, 4.1, K, 1, .3 - 1.32); L[seam] -= .9
    return L, fam
def t_tdoor(p, f, K):
    x, y, z = p.T; L, fam = t_tside(p, f, K); lo = z < .52; L[lo] += .25; fam[z > 2.0] = FAM['body']; return L, fam
def t_troof(p, f, K):
    x, y, z = p.T; L = np.full(len(x), -.9); fam = np.full(len(x), FAM['steel']); L[line(x, 1.025, K)] -= .8; L[line(x, 1.025, K, 1, 1 / K)] += .45
    L += cl(fbm(x * .5, y * 1.1, 71), .40, .62, .5, .4); ru = fbm(x * 1.2, y * 1.2, 73) > .70; fam[ru] = FAM['rust']
    L[(f >> 1) != 2] -= .3; return L, fam
def t_tfront(p, f, K):
    x, y, z = p.T; n = len(x); fam = np.full(n, FAM['body']); L = np.full(n, .1); c = (z > .52) & (z < .74); fam[c] = FAM['cream']; L[c] -= .1
    c2 = z > 2.15; fam[c2] = FAM['cream']; L[c2] -= .5; ce = np.abs(y - 1.52) < .42; L[ce] -= .4; L[np.abs(np.abs(y - 1.52) - .42) < .5 / K] -= .9
    L -= np.where(fbm(y * 1.2, z * 1.2, 83) > .58, .6, 0); return L, fam
def t_ifloor(p, f, K):
    x, y, z = p.T; L = np.full(len(x), -.35); L += cl(fbm(x * .9, y * .9, 91), .38, .66, .4, .3)
    k = min(K, 34); sp = H(np.floor(x * k), np.floor(y * 1.2 * k), 92); L[sp > .93] += .55; L[sp < .05] -= .5
    ai = np.abs(y - 1.5) < .55; L[ai] += .25; L[np.abs(np.abs(y - 1.5) - .55) < .5 / K] -= .8; L[line(x, 2.05, K, 1, .3)] -= .5
    return L, np.full(len(x), FAM['steel'])
def t_iwall(p, f, K):
    x, y, z = p.T; u = np.where((f >> 1) == 1, x, y); fam = np.full(len(x), FAM['cream']); L = np.full(len(x), -1.15); L[line(u, 1.025, K, 1, .3)] -= .6
    L += cl(fbm(u * .8, z * .8, 93), .4, .65, .4, .3); low = z < .9; fam[low] = FAM['body']; L[low] += .45; L[(z > .9) & (z < .9 + 1.4 / K)] += .6
    s = vn(u * 3.1, z * .3, 95) > .78; L[s] -= .5; return L, fam
def t_seat(p, f, K):
    x, y, z = p.T; L = np.where(f == 5, .3, -.5) + cl(fbm(x * 2, (y + z) * 3, 97), .36, .7, .4, .3); L[line(x, .5, K, 1, .05)] -= .9
    tear = fbm(x * 2.6, (y + z) * 2.6, 98) > .74; fam = np.full(len(x), FAM['seat']); fam[tear] = FAM['rust']; L[tear] -= .3; return L, fam
def t_idoor(p, f, K):
    x, y, z = p.T; L = np.full(len(x), -.6); L[line(y, .7, K, 1, 1.5)] -= 1; L += cl(fbm(y * 1.5, z, 99), .4, .7, .4, .3); return L, np.full(len(x), FAM['body'])
def solid(fam, base=0., noise=.0, sidedark=.6):
    def g(p, f, K):
        x, y, z = p.T; L = np.full(len(x), base) - np.where((f == 5), 0, sidedark * .5) - np.where(f == 0, sidedark * .5, 0)
        if noise: L += cl(fbm((x + y) * 2, (z + y) * 2, 12), .4, .66, noise * .5, noise * .4)
        return L, np.full(len(x), FAM[fam])
    return g
def t_vfront(p, f, K):
    x, y, z = p.T; n = len(x); L = np.full(n, 5.0); fam = np.full(n, FAM['glow'])
    iy = np.floor((y + 3.05) / .12); iz = np.floor((z - .55) / .24); fy = np.mod(y + 3.05, .12); fz = np.mod(z - .55, .24)
    can = (fz > .05) & (fz < .19) & (fy > .025); r = H(iy, iz, 7); fam[can] = np.where(r < .3, FAM['yell'], np.where(r < .55, FAM['seat'], np.where(r < .75, FAM['rust'], FAM['cream'])))[can]
    L[can] = 4.0 + (r[can] - .5) * 2; L[can & (r > .82)] = 1.5; fam[can & (r > .82)] = FAM['stone']; L[(fz < .05)] = 2.5; return L, fam
def t_poster(p, f, K):
    x, y, z = p.T; u = np.where((f >> 1) == 1, x, y); L = np.full(len(x), .1) + cl(fbm(u * 1.2, z * 1.2, 101)); fam = np.full(len(x), FAM['cream'])
    torn = fbm(u * 1.5, z * 1.5, 103) > .58; fam[torn] = FAM['stone']; L[torn] = -.8; L[line(z, .3, K, 1, .1) & ~torn & (np.mod(u, 1.7) > .5)] -= .7; return L - .6, fam
def t_roofunit(p, f, K):
    x, y, z = p.T; L = np.where(f == 5, -.3, -1.1); L[(f == 5) & line(x, .16, K)] -= 1.2; return L, np.full(len(x), FAM['steel'])
def t_grate(p, f, K):
    x, y, z = p.T; u = np.where((f >> 1) == 1, x, y); L = np.where(np.mod(z, .16) < 1 / K, .4, -1.8); return L, np.full(len(x), FAM['steel'])
def t_wheel(p, f, K):
    x, y, z = p.T; r = np.hypot(x, z); a = np.arctan2(z, x); L = np.where(r > .36, 1.2, -.4); L[(np.mod(a, 1.047) < .35) & (r < .36)] += .8; return L, np.full(len(x), FAM['steel'])

def t_clock(p, f, K):
    x, y, z = p.T; u = -(y + 1.10); v = z - 3.0; r = np.hypot(u, v); w = 1.0 / K; L = np.where(r < .36, 6.2, 1.2); fam = np.where(r < .36, FAM['glow'], FAM['steel'])
    a = np.arctan2(u, v); tick = (r > .27) & (r < .34) & (np.abs(np.mod(a + .26, np.pi / 2) - .26) < .16); L[tick] = 3
    def hand(ang, ln): d = np.abs(u * np.cos(ang) - v * np.sin(ang)); al = u * np.sin(ang) + v * np.cos(ang); L[(d < w * .55) & (al > -.04) & (al < ln)] = .5
    hand(-.12, .20); hand(-.32, .31); return L, fam                                   # three minutes to midnight
TEX = dict(FLOOR=t_floor, EDGE=t_edge, TACT=t_tact, PFACE=t_floor, BED=t_bed, SLEEPER=t_sleeper, RAIL=t_rail, WALL=t_wall, CONC=t_conc, COL=t_col,
  PIPE=solid('steel', -.2, .8, 1.2), CABLE=solid('cloth', .2, 0, .6), LBODY=solid('steel', -.3, 0, 1), TUBE=solid('glow', 0), WLAMP=solid('glow', 0), ITUBE=solid('glow', 0),
  BENCH=solid('rust', 1.0, .8, 1.4), VBODY=solid('body', .2, .5, 1), VFRONT=t_vfront, CAB=solid('steel', .1, .7, 1.2), CLOCK=t_clock, POSTER=t_poster,
  TUNNEL=t_conc, TSIDE=t_tside, TROOF=t_troof, TFRONT=t_tfront, TDOOR=t_tdoor, GLASS=solid('body', -1), HEAD=solid('glow', 0), TUNDER=solid('steel', -1.2, .6), WHEEL=t_wheel,
  IFLOOR=t_ifloor, IWALL=t_iwall, SEAT=t_seat, POLE=solid('steel', 1.2, 0, .8), IDOOR=t_idoor, ICEIL=solid('cream', -.6), CUT=solid('void', 0), PAPER=solid('cream', .4, .5, 0), BIN=solid('steel', -.4, .5, 1),
  RUBBER=solid('cloth', -.8), ADV=t_poster, ROOFUNIT=t_roofunit, DARKBOX=solid('void', -3), GRATE=t_grate)
CHARFAM = {M['SKIN']: ('skin', .35), M['HAIR']: ('hair', -1.0), M['COAT']: ('coat', -.25), M['TROU']: ('cloth', .1), M['SHOE']: ('cloth', -.6), M['COLLAR']: ('coat', -.35), M['WATCH']: ('steel', 2.0), M['EYEW']: ('eye', 1)}
EMIT = {}   # filled by scenes: mat -> (hue, level)
