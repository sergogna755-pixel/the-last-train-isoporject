"""The train: one builder for every car. Groups: BODY, ROOF, NEAR (platform-side wall), FAR (tunnel-side wall), DOOR+ / DOOR- leaves.
Local x=0 is the centre of the door the man will use; the whole train is moved by the group offset only."""
import numpy as np
from .mats import M
from .core import CAM, SHD, REF, ALL, GLS
BODY, ROOF, NEAR, FAR, DP, DM, GL, GLP, GLM = 10, 11, 12, 13, 14, 15, 16, 17, 18
STUB = 19; PPOLE = 20
GROUPS = (BODY, ROOF, NEAR, FAR, DP, DM, GL, GLP, GLM, STUB, PPOLE)
Y0, Y1 = .12, 2.92; ZT = 2.52; DOORS1 = (0.0, 4.1); X_FRONT = -4.6; X_END = 6.05
DW = .66; WZ0, WZ1 = .95, 1.98
def car(S, x0, x1, doors, front=False, glass=True):
    b = S.box; m = M; I = {}
    # floor / underframe
    b(x0, Y0, -.06, x1, Y1, 0, m['IFLOOR'], BODY); b(x0, Y0 + .02, -.34, x1, Y1 - .02, -.06, m['TUNDER'], BODY)
    b(x0 + .4, .5, -.62, x1 - .4, 2.6, -.34, m['TUNDER'], BODY)
    # roof
    b(x0, Y0, ZT - .12, x1, Y1, ZT, m['ICEIL'], ROOF); b(x0, Y0 - .0, ZT, x1, Y0 + .16, ZT + .05, m['TROOF'], ROOF); b(x0, Y1 - .16, ZT, x1, Y1, ZT + .05, m['TROOF'], ROOF)
    b(x0 + .04, Y0 + .16, ZT, x1 - .04, Y1 - .16, ZT + .16, m['TROOF'], ROOF); b(x0 + .1, Y0 + .55, ZT + .16, x1 - .1, Y1 - .55, ZT + .22, m['TROOF'], ROOF)
    for x in np.arange(x0 + 1.6, x1 - 1.2, 4.1):
        b(x, Y0 + .75, ZT + .22, x + 1.5, Y1 - .75, ZT + .46, m['ROOFUNIT'], ROOF)
    # side walls
    for (ya, yb, g) in ((Y0, Y0 + .06, NEAR), (Y1 - .06, Y1, FAR)):
        edges = [x0] + [v for d in doors for v in (d - DW, d + DW)] + [x1]
        for i in range(0, len(edges), 2):
            a, c = edges[i], edges[i + 1]; L = c - a
            if L > 2.0: w0, w1 = a + .66, c - .66
            elif L > 1.2: w0, w1 = a + (.62 if i else .3), c - (.3 if i else .62)
            else: w0 = w1 = None
            if w0 is None or w1 - w0 < .3: b(a, ya, -.34, c, yb, ZT, m['TSIDE'], g); continue
            mid = (a + c) / 2 if L > 2.0 else None
            if mid is None: b(a, ya, -.34, c, yb, ZT, m['TSIDE'], g, hole=2, h=(w0, w1, WZ0, WZ1, .1)); 
            else:
                b(a, ya, -.34, mid, yb, ZT, m['TSIDE'], g, hole=2, h=(w0, mid - .035, WZ0, WZ1, .1)); b(mid, ya, -.34, c, yb, ZT, m['TSIDE'], g, hole=2, h=(mid + .035, w1, WZ0, WZ1, .1))
            b(w0 - .04, ya + .025, WZ0 - .04, w1 + .04, ya + .035, WZ1 + .04, m['GLASS'], GL if g == NEAR else FAR, flags=GLS)
        for d in doors: b(d - DW, ya, 2.17, d + DW, yb, ZT, m['TSIDE'], g); b(d - DW, ya, -.34, d + DW, yb, -.02, m['TSIDE'], g)
    # door leaves (inside the wall; slide into pockets)
    for d in doors:
        for (g, gg, s) in ((DP, GLP, 1), (DM, GLM, -1)):
            xa, xb = (d + .004, d + DW + .01) if s > 0 else (d - DW - .01, d - .004); wa, wb = (xa + .10, xb - .10)
            b(xa, Y0 + .065, 0, xb, Y0 + .115, 2.19, m['TDOOR'], g, hole=2, h=(wa, wb, .72, 2.08, .08))
            b(wa - .03, Y0 + .085, .69, wb + .03, Y0 + .09, 2.11, m['GLASS'], gg, flags=GLS)
            r = xa if s > 0 else xb; b(r - .012, Y0 + .06, 0, r + .012, Y0 + .12, 2.19, m['RUBBER'], g)
        b(d - DW, Y1 - .13, 0, d + DW, Y1 - .07, 2.12, m['TDOOR'], FAR, hole=2, h=(d - .52, d + .52, .72, 1.98, .08))
    # interior: seats, poles, rails, ends
    edges = [x0] + [v for d in doors for v in (d - DW, d + DW)] + [x1]
    for i in range(0, len(edges), 2):
        a, c = edges[i] + .30, edges[i + 1] - .30
        if c - a < .5: continue
        for (sa, sb, ba, bb) in ((Y0 + .08, Y0 + .52, Y0 + .08, Y0 + .16), (Y1 - .52, Y1 - .08, Y1 - .16, Y1 - .08)):
            g = BODY if sa < 1 else FAR
            b(a, sa, .30, c, sb, .44, m['SEAT'], g); b(a + .05, sa, 0, c - .05, sb - (.1 if sa < 1 else 0), .30, m['TUNDER'], g); b(a, ba, .44, c, bb, .92, m['SEAT'], g)
        for y in (Y0 + .56, Y1 - .56):
            for x in (a - .02, c + .02): b(x - .022, y - .022, 0, x + .022, y + .022, ZT - .1, m['POLE'], NEAR if y < 1.5 else FAR)
    b(x0, Y1 - .62, 1.93, x1, Y1 - .58, 1.97, m['POLE'], FAR)
    for i in range(0, len(edges), 2): b(edges[i], Y0, -.34, edges[i + 1], Y0 + .06, .34, m['TSIDE'], STUB, flags=CAM)      # cut wall for interior shots
    for d in doors: b(d - DW, Y0, -.34, d + DW, Y0 + .06, -.01, m['TSIDE'], STUB, flags=CAM)
    if front:
        b(5.30 - .022, 1.08 - .022, 0, 5.30 + .022, 1.08 + .022, ZT - .1, m['POLE'], PPOLE)
        yc = 1.52
        b(x0 - .10, Y0, -.40, x0, .86, ZT, m['TFRONT'], BODY, hole=3, h=(.30, .80, .98, 1.92, .1)); b(x0 - .10, .86, -.40, x0, 2.18, ZT, m['TFRONT'], BODY, hole=3, h=(1.14, 1.90, .98, 1.92, .1)); b(x0 - .10, 2.18, -.40, x0, Y1, ZT, m['TFRONT'], BODY, hole=3, h=(2.24, 2.74, .98, 1.92, .1))
        b(x0 + .9, Y0 + .06, 0, x0 + 1.0, Y1 - .06, ZT - .1, m['IWALL'], BODY)
        b(x0 - .16, .9, 2.12, x0 - .1, 2.14, 2.36, m['LBODY'], BODY)
        for k, y in enumerate((.42, 2.62)):
            b(x0 - .17, y - .19, .50, x0 - .1, y + .19, .84, m['LBODY'], BODY); I[f'head{k}'] = b(x0 - .19, y - .14, .55, x0 - .17, y + .14, .79, m['HEAD'], BODY, flags=CAM | REF)
        b(x0 - .42, 1.30, -.62, x0 - .1, 1.74, -.40, m['TUNDER'], BODY); b(x0 - .2, .3, -.86, x0 - .05, 2.74, -.45, m['TUNDER'], BODY)
        for y in (.85, 2.29): b(x0 + .1, y - .06, -.93, x0 + .9, y + .06, -.13, m['WHEEL'], BODY)
    else: b(x0, Y0 + .06, 0, x0 + .06, Y1 - .06, ZT - .1, m['IWALL'], BODY)
    if not front or x1 < 1e9:
        for (ya, yb, h) in ((Y0 + .06, 1.10, None), (1.94, Y1 - .06, None)): b(x1 - .06, ya, 0, x1, yb, ZT, m['IWALL'], BODY)
        b(x1 - .06, 1.10, 0, x1, 1.94, ZT, m['IDOOR'], BODY, hole=3, h=(1.26, 1.78, .95, 1.98, .06)); b(x1 - .05, 1.2, .9, x1 - .045, 1.84, 2.0, m['GLASS'], BODY, flags=GLS)
        b(x1, Y0 + .3, -.3, x1 + .5, Y1 - .3, ZT - .1, m['RUBBER'], BODY)
    return I
def build(S):
    I = car(S, X_FRONT, X_END, DOORS1, front=True)
    car(S, X_END + .5, X_END + .5 + 11.2, (X_END + 2.5, X_END + 6.6, X_END + 10.0))
    return I
def place(S, x, z=0., door=0.):
    """x: train offset (0 = stopped); door 0 closed .. 1 open"""
    for g in GROUPS: S.off[g] = (x, 0, z)
    s = .60 * door
    for g in (DP, GLP): S.off[g] = (x + s, 0, z)
    for g in (DM, GLM): S.off[g] = (x - s, 0, z)
INT_LAMPS = [(-4.0, -2.6), (-1.6, .2), (.6, 1.6)]             # working ceiling tubes of car 1; the far end (x>2) is dead
DEAD = (2.6, 3.7)
INT_LAMPS2 = [(7.4, 9.4), (10.6, 12.6), (13.8, 15.8)]
