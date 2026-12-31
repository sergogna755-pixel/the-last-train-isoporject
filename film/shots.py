"""THE LAST TRAIN — shot list, light cues, train/door timing. frame(f) -> palette indices (320,180)."""
import numpy as np
from . import core as C, station, train, man, face, acting, fx
from .acting import kf, sm, osc
from .mats import M, H, wet
from .palette import DARKER, FAM
from .view import View
from .render import render
FPS, N = 30, 720
S = C.Scene(); ID = station.build(S); TID = train.build(S); S.freeze(); S.upload()
INK = dict(clip=lambda p, f: (p[:, 0] > 9.0) & (p[:, 2] + (p[:, 0] - 9.0) / .6 > 5.1))
# name, first frame, view(t)
def _pan(K, at, a, b, t0, t1, **k):
    def v(t): q = kf(t, (t0, a), (t1, b)); return View(K, at, (int(round(q[0])), int(round(q[1]))), **k)
    return v
def _fix(K, at, px, **k): return lambda t: View(K, at, px, **k)
# name, first film frame, performance time at that frame, camera. Performance time may skip a few still frames at a cut.
SHOTS = [
 ('wide',      0,  0.0,    _pan(12, (0, -1.25, 0), (46, 238), (62, 222), -.9, 1.7)),
 ('watch',    76,  2.5333, _fix(30, (.10, -1.38, 0), (84, 196))),
 ('arrival', 124,  4.1333, _pan(12, (0, -1.25, 0), (54, 232), (62, 224), 5.1, 7.7)),
 ('doors',   234,  8.0,    _pan(25, (0, -1.0, 0), (104, 212), (120, 200), 9.7, 11.7)),
 ('inside',  346, 11.7333, _pan(30, (.3, 1.2, 0), (94, 200), (38, 236), 12.9, 15.3)),
 ('faceA',   480, 16.5333, _fix(172, (.78, 1.42, 1.66), (92, 142), e=.8, f=1.25, flip=-1)),
 ('faceB',   514, 17.6667, _fix(172, (4.30, 1.50, 1.66), (92, 142), e=.8, f=1.25)),
 ('two',     576, 19.7333, _fix(30, (.3, 1.2, 0), (38, 236))),
 ('back',    606, 20.7333, _fix(27, (0, -.4, 0), (88, 210))),
 ('window',  652, 22.2667, _fix(112, (.53, .385, 1.65), (68, 116), e=.8, f=1.25)),
]
CUTS = [s[1] for s in SHOTS]
def shot(f): return [s for s in SHOTS if s[1] <= f][-1]
def act(f): s = shot(f); return s[2] + (f - s[1]) / FPS
def film(t):                                             # performance time -> film seconds (used by the soundtrack)
    for s, n in zip(SHOTS, SHOTS[1:] + [(0, N, 99, 0)]):
        if t < s[2] + (n[1] - s[1]) / FPS or n[2] == 99: return s[1] / FPS + max(0, t - s[2])
# ---- train motion: rolls in at speed, brakes for ~2.8 s, last centimetres soften, then the body settles on its springs
T_IN, T_STOP, DIST = 4.78, 7.66, 13.9
def train_x(t):
    if t < T_IN: return DIST + (T_IN - t) * 10.4
    if t < T_STOP: return DIST * (1 - (t - T_IN) / (T_STOP - T_IN)) ** 2.15
    return -.050 * np.exp(-6.5 * (t - T_STOP)) * np.sin(2 * np.pi * 2.3 * (t - T_STOP))
def train_v(t): return (train_x(t - .02) - train_x(t + .02)) / .04
def train_z(t):
    v = abs(train_v(t)); x = train_x(t); j = np.mod(x, 1.9) < .22; return (.085 if j and v > .8 else 0.) - .05 * np.exp(-5 * max(0, t - T_STOP)) * np.sin(2 * np.pi * 1.9 * (t - T_STOP)) * (t > T_STOP)
# ---- doors: latch releases, leaves accelerate, brake, bounce on the stop; closing is slower, last gap creeps
def door(t):
    if t < 8.40: return 0.
    if t < 8.62: return .022 * sm((t - 8.40) / .06)
    if t < 9.34:
        u = (t - 8.62) / .72; e = u * u * (3 - 2 * u) if u < 1 else 1; return .022 + .978 * (e * .75 + .25 * u)
    if t < 21.05: return 1 - .035 * np.exp(-9 * (t - 9.34)) * abs(np.sin(2 * np.pi * 3.2 * (t - 9.34)))
    u = (t - 21.05) / 1.87
    if u < 1: return 1 - (.12 * sm(u / .15) + .80 * np.clip((u - .08) / .72, 0, 1) ** 1.15 * (u > .08) + .08 * sm((u - .82) / .18)) if u < .999 else 0
    return .012 * np.exp(-14 * (t - 22.92)) * abs(np.sin(2 * np.pi * 5 * (t - 22.92)))
def buzz(t, sd, p):                                      # stepped electrical flicker, 15 Hz decisions
    return 1. if H(int(t * 15), sd, 1) > p else .25
def lampA(t):                                            # the lamp over the man: strikes twice at frame 0, then holds; one dip as the train nears
    if t < .10: return .35
    if t < .17: return 1.
    if t < .27: return .25
    if 5.02 < t < 5.09 or 5.20 < t < 5.26: return .45
    return 1.
def lampB(t):                                            # the dying lamp down the platform
    if t < .55: return .15
    if t < 2.2: return buzz(t, 3, .45)
    if t < 4.6: return .9 if (t % 1.7) > .22 else .3
    return .12 if t > 5.3 else buzz(t, 4, .5)
def cabin(t):                                            # train interior: rock steady until the very end
    if 23.05 <= t < 23.13 or 23.28 <= t < 23.51: return 0.
    return 1.
def lights(t, name):
    L = []; hz = []
    def add(l, h=0): L.append(l); hz.append(h)
    a, b = lampA(t), lampB(t)
    for k, I in ((2, 2.5 * a), (3, 1.5 * b)):
        x, y = station.LAMPS[k]; add(C.lamp((x - .6, y - .08, 2.98), (x + .6, y - .08, 2.98), I=I * (.42 if name == 'window' else 1), R=7.5, hue=1, n=3), 1)
    bl = 1.45 * (1 if not (1.55 < t < 1.72 or 3.0 < t < 3.08) else .6); add(C.lamp((8.32, 3.62, 2.35), I=bl, R=4.4, hue=2)); add(C.lamp((-7.1, 4.0, 2.5), I=1.2, R=4., hue=2))
    v = .95 + (.18 if int(t * 1.3) % 3 == 0 else 0); add(C.lamp((7.55, -2.6, 1.2), I=v, R=3.6, hue=0)); add(C.lamp((8.3, -1.1, 3.0), I=.55, R=2.6, hue=2))
    if t > 4.2:
        tx = train_x(t); on = sm((t - 4.2) / .5); xf = train.X_FRONT + tx
        if tx > .6 or name in ('arrival',):
            for y in (.42, 2.62): add(C.spot((xf - .22, y, .72), (-1, -.10 if y < 1 else 0, -.10), I=2.6 * on, R=13, hue=2, a0=.62, a1=.97, soft=.035), .8)
        c = cabin(t); inside = name in ('inside', 'faceA', 'faceB', 'two')
        for x0, x1 in train.INT_LAMPS: add(C.lamp((x0 + tx, 1.52, 2.24), (x1 + tx, 1.52, 2.24), I=({'inside': 1.9, 'two': 1.9, 'faceA': .85, 'faceB': 1.5}[name] if inside else 2.7) * c, R=5.0 if inside else 6.5, hue=0, n=3, soft=.3))
        if not inside:
            for x0, x1 in train.INT_LAMPS2: add(C.lamp((x0 + tx, 1.52, 2.24), (x1 + tx, 1.52, 2.24), I=2.7, R=6, hue=0, n=2, soft=.3))
        d = kf(t, (15.0, 0.), (16.4, .30), (17.75, .34), (18.7, 1.35), (24, 1.35)) * c
        if d > 0: add(C.lamp((train.DEAD[0], 1.45, 2.24), (train.DEAD[1], 1.45, 2.24), I=d, R=3.8, hue=0, n=3, soft=.3))
    return L, hz
def emits(t):
    a, b = lampA(t), lampB(t); e = {ID['tube2']: (1, 2.2 + 5.3 * a), ID['tube3']: (1, 1.6 + 5.4 * b), ID['tube0']: (1, 1.2), ID['tube1']: (1, 1.2), ID['bulk']: (2, 7.2), ID['bulk2']: (2, 7.2), ID['led']: (1, 5.5 if (t % 1.4) < .7 else 1.5)}
    h = 7.6 * sm((t - 4.1) / .3); e[TID['head0']] = e[TID['head1']] = (2, max(2, h)); return e
RIPPLES = [(-.95, -2.18, .62), (-.95, -2.18, 2.86), (3.1, -1.3, 1.6), (3.1, -1.3, 4.9)]
def frame(f, raw=False):
    t = act(f); name, f0, a0, vf = shot(f); V = vf(t); lt, hz = lights(t, name); em = emits(t)
    inside = name in ('inside', 'two'); near = name in ('faceA', 'faceB'); S.vis[:] = 15
    if t < 4.15:
        for g in train.GROUPS: S.vis[g] = 0
    else: train.place(S, train_x(t), train_z(t) if name == 'arrival' else 0., door(t))
    S.vis[train.STUB] = 0
    if inside or name == 'faceB':
        for g in (train.ROOF, train.NEAR, train.DP, train.DM): S.vis[g] = C.SHD
        for g in (train.GL, train.GLP, train.GLM): S.vis[g] = 0
        S.vis[train.STUB] = C.CAM
    if name == 'faceA': S.vis[train.ROOF] = S.vis[train.FAR] = C.SHD; S.vis[0] = 0
    if near: S.vis[train.PPOLE] = 0
    # cast
    cast = []; infos = {}
    pm = acting.man(t); 
    if V.K < 40: pm['hpitch'] -= .22                       # high lens: heads tip a little toward it so faces survive at 6-9 px
    show_m = name not in ('faceB',); show_d = name in ('inside', 'faceB', 'two', 'back', 'window')
    if show_m: a, s, inf = man.build(pm, len(cast)); infos[len(cast)] = inf; cast.append((a, s))
    if show_d:
        pd = acting.double(t)
        if name in ('inside', 'two', 'back'): pd['hpitch'] -= .10
        if name == 'window' and cabin(t) < .5: pd.update(smile=0., brow=1., eye=1.5, mouth=.45, pale=1.)          # dark glass = mirror: his own fear looks back
        a, s, inf = man.build(pd, len(cast)); infos[len(cast)] = inf; cast.append((a, s))
    mirror = None; rp = acting.reflection(t)
    if rp is not None: a, s, _ = man.build(rp); mirror = [(a, s)]
    cfg = dict(INK); cfg['haze'] = ([1 if h else 0 for h in hz], .11 if t < 4.2 or name != 'arrival' else .16); cfg['ripples'] = RIPPLES; cfg['clock'] = 1.; cfg['vend'] = 1. if int(t * 1.3) % 3 else .93
    cfg['amb'] = .37; cfg['anchor'] = (-V.px[0], -V.px[1])
    if name == 'arrival': cfg['throat'] = .22
    if inside: cfg.update(haze=None, amb=.26)
    if V.K < 40: cfg['chbase'] = 1.35
    if near: cfg.update(haze=None, amb=.44 if name == 'faceB' else .32, chbase=.8)
    if name == 'faceB': lt.append(C.lamp((3.2, 1.2, 2.45), I=kf(t, (17.7, .10), (18.7, 1.0), (24, 1.0)), R=3.2, hue=0, soft=.2)); hz.append(0)
    if name == 'faceA': lt.append(C.lamp((2.1, 1.75, 2.25), I=.75, R=3.0, hue=0, soft=.2)); hz.append(0)
    if name == 'back': lt.append(C.lamp((-.15, -.40, 2.38), I=.8, R=1.9, hue=0, soft=.2, sh=0)); hz.append(0)
    if name == 'window': lt.append(C.lamp((.10, .165, 2.02), I=1.05 * (cabin(t) * .80 + .20), R=1.7, hue=0, soft=.2, sh=0)); hz.append(0)      # door lamp inside the frame: lights his face, not the paint
    if cfg.get('haze'): cfg['haze'] = (hz, cfg['haze'][1])
    def post(F):
        ch = F.id >= 100000; hr = ch & (F.fam == FAM['hair']); F.lvl[hr] = np.minimum(F.lvl[hr], 3.1 if V.K < 40 else 4.2)      # brown hair stays brown under a hard lamp
        face.paint(F, infos); x, y = station.LAMPS[2]
        if name in ('wide', 'watch', 'arrival', 'doors', 'back'):
            fx.halo(F, (x - .66, y - .08, station.LZ), (x + .66, y - .08, station.LZ), 1, lampA(t)); x3, y3 = station.LAMPS[3]; fx.halo(F, (x3 - .66, y3 - .08, station.LZ), (x3 + .66, y3 - .08, station.LZ), 1, lampB(t))
            fx.rods(F, station.LAMPS, station.LZ); w = acting.wind(t); fx.dust(F, t, (x, y - .1), (1.1, 1.0, 2.7), 16 if V.K < 16 else 13, 5, w)
            fx.cable(F, 7.9, -.75, 5.2, 3.7, .10 * np.sin(t * 1.5) + w * .5 * np.sin(t * 6)); fx.cable(F, 2.2, -3.2, 5.2, 3.5, .06 * np.sin(t * 1.3 + 1) + w * .35 * np.sin(t * 5 + 1))
            for (rx, ry, rt) in RIPPLES: fx.drip(F, t, rx, ry, rt)
            px, py, pz, pk = paper(t); fx.paper(F, px, py, pz, pk)
        if inside:                                         # outside the car falls away into the dark
            p = F.g.pos.reshape(V.H, V.W, 3); out = ((p[..., 1] < train.Y0 - .01) | (p[..., 1] > train.Y1 + .01) | (p[..., 0] > train.X_END + .01) | (F.id < 0)) ; F.lvl = np.where(out, np.minimum(F.lvl * .55, 2.6), F.lvl)
        if near:
            p = F.g.pos.reshape(V.H, V.W, 3); bg = F.id < 100000; none = F.id < 0; F.lvl[none] = 1.5; F.fam[none] = FAM['stone']; F.lvl = np.where(bg, np.minimum(F.lvl, 3.1), F.lvl)
        if name == 'window':
            who = F.face == 100; F.lvl = np.where(who, np.minimum(F.lvl * .52, 3.1), F.lvl)                    # protagonist: dark silhouette against the lit glass
    F = render(S, V, lt, cast, em, cfg, t, post, mirror); idx = F.idx
    if t > 24.02: idx = fade(F, idx, (t - 24.02) / .42)
    return F if raw else idx
def paper(t):
    """newspaper: lies still, lifts in the piston wind, skids, settles"""
    if t < 5.45: return -1.9, -3.25, 0., 0
    u = t - 5.45; T = 1.9; e = 1 - (1 - min(1, u / T)) ** 2.2; z = .30 * np.sin(np.pi * min(1, u / T)) ** 2 * abs(np.sin(u * 4.4)); return -1.9 - 3.1 * e, -3.25 - .5 * e, z, int(u * 7) if u < T else 13
def fade(F, idx, u):
    """palette fade: whole picture steps down its ramps; the face and the smile go last"""
    g = F.g; keep = np.zeros(idx.shape, bool); who = F.face == 101; keep[who] = np.isin(F.prims['part'][F.id[who] - 100000], (10, 14, 15)); out = idx.copy(); s = np.clip(u * 9, 0, 9)
    for k in range(9):
        q = np.where(keep, s - 3.2, s) - k; m = F.bay < q; out[m] = DARKER[out[m]]
    if u >= 1: out[:] = 0
    return out
