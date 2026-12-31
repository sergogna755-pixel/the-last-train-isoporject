"""Part 2 stage: the same station and train as part 1, plus the exit stairs (never in frame in part 1).
Static scenery is split into groups so the camera may also look from the opposite side (flip = -1)."""
import numpy as np
from film import core as C, station, train, man, face, fx, shots as P1
from film.mats import M
from film.palette import FAM
from film.render import render
WALL, END, STAIR, NEARW, CAR2, POLES, SIDEW = 30, 31, 32, 33, 34, 35, 36
XE = station.XE; YA, YB = -7.3, -4.95                      # exit opening in the end wall
X0, RUN, RISE, NS = XE + 1.3, .30, .175, 16                 # first riser, tread, riser, steps
XT, ZT = X0 + NS * RUN, NS * RISE
def stair_z(x):
    """height of the floor under a foot at x"""
    return 0. if x < X0 else min(ZT, (np.floor((x - X0) / RUN) + 1) * RISE)
def build():
    S = C.Scene(); ID = station.build(S); n0 = len(S.b); TID = train.build(S); m = M
    for i in range(n0):                                    # regroup: far wall with its pipes, end wall with its fittings
        lo, hi, mt, g, fl, ho, h = S.b[i]
        if lo[1] >= 3.0 and lo[0] < XE - .01 or (lo[0] >= XE - .2 and lo[1] >= 3.0): S.b[i] = (lo, hi, mt, WALL, fl, ho, h)
        elif lo[0] >= XE - .2: S.b[i] = (lo, hi, mt, END, fl, ho, h)
        if (lo[0], lo[1], hi[1]) == (XE, -7.4, .02): S.b[i] = ((XE, YB, 0), hi, mt, END, fl, ho, h)      # wall now stops at the exit
    for i in range(n0, len(S.b)):                          # end of car 1, the gangway and all of car 2: one group, so it can be lifted off for the reverse angle
        lo, hi, mt, g, fl, ho, h = S.b[i]
        if lo[0] >= train.X_END - .07: S.b[i] = (lo, hi, mt, CAR2, fl, ho, h)
        elif g == train.NEAR and abs(hi[0] - lo[0] - .044) < 1e-3 and lo[2] == 0: S.b[i] = (lo, hi, mt, POLES, fl, ho, h)      # hand poles by the doors: the reverse shot lifts them off his back
    b = S.box
    b(XE, -7.4, 2.7, XE + .4, YB, 5.2, m['WALL'], END); b(XE - .05, YB - .14, 0, XE + .4, YB, 2.84, m['CONC'], END); b(XE - .05, YA - .1, 2.7, XE + .4, YB, 2.84, m['CONC'], END)
    b(XE, YA - .1, 0, XE + .4, YA, 2.7, m['CONC'], END)
    # passage, steps, landing
    b(XE, YA, -.3, X0, YB, 0, m['FLOOR'], STAIR)
    for k in range(NS):
        x = X0 + k * RUN; z = (k + 1) * RISE; b(x, YA, -.3, x + RUN, YB, z - .035, m['CONC'], STAIR); b(x - .02, YA, z - .035, x + RUN, YB, z, m['EDGE'], STAIR)
    b(XT, YA, -.3, XT + 2.4, YB, ZT, m['FLOOR'], STAIR)
    b(XE + .4, YB, -.3, XT + 2.4, YB + .3, ZT + 5.5, m['WALL'], STAIR); b(XE + 4, -14, -1.4, XT + 6, YA - .16, -1.1, m['BED'], STAIR)                                     # far side wall, tiled
    b(XT + 2.4, YA - .1, ZT, XT + 2.8, YA + .35, ZT + 3.0, m['WALL'], STAIR); b(XT + 2.4, YB - .35, ZT, XT + 2.8, YB + .3, ZT + 3.0, m['WALL'], STAIR); b(XT + 2.4, YA, ZT + 2.45, XT + 2.8, YB, ZT + 3.0, m['WALL'], STAIR)
    for k in range(110):                                                                                    # hand rail follows the slope
        x = XE + .6 + k * .06; z = .92 + max(0, min(ZT, (x - X0 + .15) / RUN * RISE)); b(x, YB - .12, z, x + .064, YB - .06, z + .075, m['POLE'], STAIR)
        if k % 20 == 6: b(x, YB - .12, z - .1, x + .05, YB, z + .02, m['LBODY'], STAIR)
    ids = dict(ID); zl = 2.35 + (X0 + 2.2 - X0) / RUN * RISE
    ids['stair'] = b(X0 + 2.1, YB - .12, zl, X0 + 2.4, YB, zl + .26, m['WLAMP'], STAIR, flags=C.CAM | C.REF); b(X0 + 2.05, YB - .16, zl + .26, X0 + 2.45, YB, zl + .32, m['LBODY'], STAIR)
    b(XE - 7, YB, -.3, XE + .4, YB + .3, ZT + 5.5, m['WALL'], SIDEW, flags=C.CAM)      # only in the stairs shot: closes the view to the left
    b(XE + .4, YA - .16, -1.4, X0, YA, .12, m['CONC'], NEARW); 
    for k in range(NS): x = X0 + k * RUN; b(x, YA - .16, -1.4, x + RUN, YA, (k + 1) * RISE + .10, m['CONC'], NEARW)     # low kerb instead of the near wall
    b(XT, YA - .16, -1.4, XT + 2.4, YA, ZT + .1, m['CONC'], NEARW)
    S.freeze(); return S, ids, TID
S, ID, TID = build()
def upload(): S.upload()
upload()
def show(train_on=True, xt=0., zt=0., d=0.):
    S.vis[:] = 15; S.vis[train.STUB] = S.vis[SIDEW] = 0
    if train_on: train.place(S, xt, zt, d); S.off[CAR2] = S.off[POLES] = (xt, 0, zt)
    else:
        for g in train.GROUPS + (CAR2, POLES): S.vis[g] = 0
def cut(*groups):
    """remove from the picture, keep the shadow"""
    for g in groups + ((POLES,) if train.NEAR in groups else ()): S.vis[g] = C.SHD
def tear(F, infos):
    """one tear runs down the cheek; pose key 'tear' 0..1 is how far it got, 1..2 it drops off and the trail follows. Kept here so part 1 modules stay untouched"""
    fc = F.face.ravel(); idf = F.id.ravel(); lvl = F.lvl.ravel(); fam = F.fam.ravel(); px = 1 / F.V.true / man.HS
    for c, inf in infos.items():
        u = inf['P'].get('tear', 0.); k = np.nonzero((fc == 100 + c) & (idf >= 100000))[0]
        if u <= 0 or not len(k) or F.V.true <= 60: continue
        X, Y, Z = ((F.g.pos[k].astype(float) - inf['c']) @ inf['R'] / inf['hs']).T; m = np.isin(F.prims['part'][idf[k] - 100000], (10, 14, 15)) & (X > .045)
        top = -.010 - .064 * max(0, u - 1); tz = -.012 - .062 * min(u, 1.); yy = Y - (.040 + .004 * np.sin((Z + .012) * 60)); run = m & (np.abs(yy) < px * .6) & (Z < top) & (Z > tz); dr = (u < 1.55) & m & (np.hypot(yy, (Z - tz) * .7) < px * 1.25)
        fam[k[run | dr]] = FAM['eye']; lvl[k[run]] = 4.6; lvl[k[dr]] = 6.2
    F.lvl = lvl.reshape(F.lvl.shape); F.fam = fam.reshape(F.fam.shape)
def draw(V, cast, lights, emit, cfg, t=0., post=None, mirror=None):
    built = [man.build(p, i) for i, p in enumerate(cast)]; chars = [(a, s) for a, s, _ in built]; infos = {i: q[2] for i, q in enumerate(built)}
    def pp(F):
        ch = F.id >= 100000; hr = ch & (F.fam == FAM['hair']); F.lvl[hr] = np.minimum(F.lvl[hr], 3.1 if V.K < 40 else 4.2); face.paint(F, infos); tear(F, infos)
        if post: post(F, infos)
    cfg = dict(dict(anchor=(-V.px[0], -V.px[1]), amb=.37, chbase=1.35 if V.K < 40 else .8, clock=1., vend=1.), **cfg)
    mir = None if mirror is None else [man.build(mirror)[:2]]
    return render(S, V, lights, chars, emit, cfg, t, pp, mir)
