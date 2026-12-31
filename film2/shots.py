"""THE LAST TRAIN, part 2. Shot list, cameras, light. frame(f) -> palette indices (320,180)."""
import numpy as np
from film import core as C, train, station, fx, shots as P1, acting as A1
from film.acting import kf, sm, R
from film.mats import H
from film.palette import FAM, DARKER
from film.view import View
from . import stage as G, acting as A
FPS = 30; S = G.S; DW, DE = .53, .455
VAN = 7.4                                                   # train speed once it is out of sight
def leave(u, t0=.22, a=2.7):                                # couplings take up, then a heavy steady pull
    v = max(0, u - t0); return -(.5 * a * v * v) * sm(v / .35 + .15) - .012 * np.exp(-9 * max(0, v)) * np.sin(2 * np.pi * 3 * v) * (v > 0)
def lights(t, a=1., b=.9, tx=None, name='', c=1., head=0., I=None):
    """part 1 lighting with the train at offset tx (None = no train)"""
    L = []; hz = []
    def add(l, h=0): L.append(l); hz.append(h)
    for k, q in ((2, 2.5 * a), (3, 1.5 * b)):
        x, y = station.LAMPS[k]; add(C.lamp((x - .6, y - .08, 2.98), (x + .6, y - .08, 2.98), I=q * (.42 if name == 'window' else 1), R=7.5, hue=1, n=3), 1)
    add(C.lamp((8.32, 3.62, 2.35), I=1.45, R=4.4, hue=2)); add(C.lamp((-7.1, 4.0, 2.5), I=1.2, R=4., hue=2))
    v = .95 + (.18 if int(t * 1.3) % 3 == 0 else 0); add(C.lamp((7.55, -2.6, 1.2), I=v, R=3.6, hue=0)); add(C.lamp((8.3, -1.1, 3.0), I=.55, R=2.6, hue=2))
    if tx is not None:
        inside = I is not None; q = (I if inside else 2.7) * c
        if head > 0:
            for y in (.42, 2.62): add(C.spot((train.X_FRONT + tx - .22, y, .72), (-1, -.10 if y < 1 else 0, -.10), I=2.6 * head, R=13, hue=2, a0=.62, a1=.97, soft=.035), .8)
        for x0, x1 in train.INT_LAMPS: add(C.lamp((x0 + tx, 1.52, 2.24), (x1 + tx, 1.52, 2.24), I=q, R=5. if inside else 6.5, hue=0, n=3, soft=.3))
        if not inside:
            for x0, x1 in train.INT_LAMPS2: add(C.lamp((x0 + tx, 1.52, 2.24), (x1 + tx, 1.52, 2.24), I=2.7 * c, R=6, hue=0, n=2, soft=.3))
    return L, hz
def emits(a, b, t=0., head=0.):
    e = P1.emits(2.); e[G.ID['tube2']] = (1, 2.2 + 5.3 * a); e[G.ID['tube3']] = (1, 1.6 + 5.4 * b); e[G.ID['led']] = (1, 5.5 if (t % 1.4) < .7 else 1.5); h = max(2, 7.6 * head)
    e[G.TID['head0']] = e[G.TID['head1']] = (2, h); e[G.ID['stair']] = (2, 7.2); return e
def cfgp(hz=None, gain=.11, **k): return dict(dict(P1.INK, haze=(hz, gain) if hz else None, ripples=P1.RIPPLES), **k)
def platform(V, t, a, b, w=0., paper=None, dust=1):
    def post(F, inf):
        x, y = station.LAMPS[2]; x3, y3 = station.LAMPS[3]; z = station.LZ
        fx.halo(F, (x - .66, y - .08, z), (x + .66, y - .08, z), 1, a); fx.halo(F, (x3 - .66, y3 - .08, z), (x3 + .66, y3 - .08, z), 1, b); fx.rods(F, station.LAMPS, z)
        if dust: fx.dust(F, t, (x, y - .1), (1.1, 1.0, 2.7), 16 if V.K < 16 else 13, 5, w)
        fx.cable(F, 7.9, -.75, 5.2, 3.7, .10 * np.sin(t * 1.5) + w * .5 * np.sin(t * 6)); fx.cable(F, 2.2, -3.2, 5.2, 3.5, .06 * np.sin(t * 1.3 + 1) + w * .35 * np.sin(t * 5 + 1))
        for q in P1.RIPPLES: fx.drip(F, t, *q)
        fx.paper(F, *(paper or P1.paper(t)))
    return post
def dim_outside(V, lo=.6, cap=2.8):
    def post(F, inf):
        p = F.g.pos.reshape(V.H, V.W, 3); xt = S.off[train.BODY][0]; out = (p[..., 1] < train.Y0 - .01) | (p[..., 1] > train.Y1 + .01) | (p[..., 0] > train.X_END + xt + .01) | (F.id < 0); ch = F.id >= 100000
        F.lvl = np.where(out & ~ch, np.where(F.id >= 0, np.clip(F.lvl * lo, 1.25, cap), 0), F.lvl)
    return post
def cold(F, c, k=1., coat=.72):
    """the hiding one is always in the cold light, so the two identical men can be told apart; k 1..0 lets the warmth back"""
    who = F.face == 100 + c; sk = who & (F.fam == FAM['skin']); on = F.bay < k                       # dissolves through the ordered dither, no blending
    F.lvl[who & (F.fam == FAM['coat'])] *= 1 - (1 - coat) * k; F.lvl[sk & on] = F.lvl[sk & on] * .86; F.fam[sk & on] = FAM['cream']; F.hue[who & on] = 0
def lens(p, d=.22): p['hpitch'] -= d; return p
# ======================================================================= shots: f(u) -> Frame, u = seconds since the cut
def depart(u):
    """continues the last lit frame of part 1: the grin slides away with the train"""
    t = 23.967 + u; tx = leave(u); G.show(True, tx, .004 * np.sin(u * 31) * sm((u - .3) / .4), 0.); V = View(112, (.53, .385, 1.65), (68, 116), e=.8, f=1.25)
    L, hz = lights(t, 1., .12, tx, 'window'); L.append(C.lamp((.10 + tx, .165, 2.02), I=1.05, R=1.7, hue=0, soft=.2, sh=0)); hz.append(0); o = A1.double(24.); o['x'] += tx; o['hyaw'] -= kf(u, (.35, 0.), (1.1, .42))
    def post(F, inf): who = F.face == 100; F.lvl = np.where(who, np.minimum(F.lvl * .52, 3.1), F.lvl)
    return G.draw(V, [A.follow(u), o], L, emits(1., .12, t), cfgp(hz, chbase=.9), t, post)
def alone(u):
    a = .3 if 1.22 < u < 1.28 or 1.36 < u < 1.41 else 1.; b = .12; tx = -13.2 - VAN * u - .9 * u * u; w = 1.15 * np.exp(-((u - .55) / .42) ** 2) + .10; G.show(tx > -28, tx if tx > -28 else 0, .02 * np.sin(u * 40), 0.)
    V = View(12, (0, -1.25, 0), (62, 222)); L, hz = lights(u, a, b, tx if tx > -28 else None); p = lens(A.alone(u * 1.22, w)); pp = -5. - 1.6 * (1 - np.exp(-max(0, u - .3) * 2.2)), -3.75, .22 * np.exp(-((u - .75) / .35) ** 2), int(u * 7) if .3 < u < 1.7 else 3
    return G.draw(V, [p], L, emits(a, b, u), cfgp(hz), u + 6, platform(V, u + 6, a, b, w * .6, pp), p)
def clock(u):
    """three minutes to midnight; the second hand strains and falls back"""
    G.show(False); V = View(118, (G.XE - .17, -1.10, 3.0), (90, 156)); b = 1.; L, hz = lights(u, 1., .5)
    k = u % .5; tw = (.085 * sm(k / .05) * np.exp(-max(0, k - .05) * 9) - .02 * np.sin(k * 60) * np.exp(-k * 12)); ang = -.105 + tw
    def post(F, inf):
        p = F.g.pos.reshape(V.H, V.W, 3); q = F.id == G.ID['clock']; hy = -(p[..., 1] + 1.10); v = p[..., 2] - 3.0; d = np.abs(hy * np.cos(ang) - v * np.sin(ang)); al = hy * np.sin(ang) + v * np.cos(ang)
        m = q & (d < .62 / V.K) & (al > -.09) & (al < .335); F.fam[m] = FAM['rust']; F.lvl[m] = 4.2; F.em[m] = False; m = q & (np.hypot(hy, v) < 2.2 / V.K); F.lvl[m] = 1.
    return G.draw(V, [], L, emits(1., .5, u), cfgp(None, amb=.42), u, post)
def stairs(u):
    G.show(False); G.cut(G.END); S.vis[G.SIDEW] = C.CAM; q = kf(u, (.1, (50, 262)), (2.1, (30, 304))); V = View(24, (G.X0, -6.1, 0), (int(round(q[0])), int(round(q[1])))); V.rays = lambda: View.rays(V, 9.); zl = 2.4 + 2.2 / G.RUN * G.RISE; fl = .55 if .82 < u < .90 else 1.
    L = [C.lamp((G.X0 + 2.25, G.YB - .3, zl), I=1.9 * fl, R=5.2, hue=2), C.lamp((G.XT + 3.1, -6.1, G.ZT + 2.0), I=3.4, R=7.0, hue=1), C.lamp((G.XE - .9, -5.2, 2.7), I=1.6, R=4.5, hue=0)]; e = emits(1., 1., u); e[G.ID['stair']] = (2, 7.2 * fl)
    return G.draw(V, [A.climb(u)], L, e, dict(wet=0, amb=.36), u)
def emerge(u):
    """the same platform: same clock, same machine, same newspaper"""
    t = u + .5; a, b = 1., P1.lampB(t + .9); G.show(False); V = View(24, (G.XE, -6.1, 0), (136, 186)); L, hz = lights(t, a, b); L.append(C.lamp((8.0, -6.3, 2.9), I=.9, R=3.2, hue=1)); hz.append(0)
    def post(F, inf): platform(V, t, a, b, 0.)(F, inf); p = F.g.pos.reshape(V.H, V.W, 3); q = (p[..., 0] > G.XE + .42) & (F.id < 100000); F.lvl = np.where(q, np.minimum(F.lvl * .45, 1.9), F.lvl)      # nobody can tell where those stairs lead
    return G.draw(V, [lens(A.emerge(u), .1)], L, emits(a, b, t), cfgp(hz, .10), t, post)
def pov(u):
    """what he sees is part 1 itself: the very same frames"""
    P1.S.upload(); F = P1.frame(79 + int(round(u * FPS)), raw=True); G.upload(); return F
def know(u, dark=0.):
    G.show(False); t = 3.4 + u; V = View(172, (5.40, -4.20, 1.66), (84, 146), e=.8, f=1.25); L, hz = lights(t, 1., .8)
    L += [C.lamp((4.3, -5.0, 2.45), I=1.25, R=3.0, hue=0, soft=.2, sh=0), C.lamp((6.3, -3.0, 1.5), I=.9, R=2.4, hue=0, soft=.2)]
    def post(F, inf):
        F.lvl = np.where(F.id < 100000, F.lvl * .80, F.lvl); cold(F, 0)
        if dark: F.lvl = np.where(F.fam == FAM['eye'], F.lvl * .8, F.lvl * (1 - .72 * dark))
    return G.draw(V, [A.know(u)], L, emits(1., .8, t), dict(amb=.36), t, post)
def two(t, k=15, at=(2.7, -2.8, 0), px=(86, 194)):
    a, b = P1.lampA(t), max(.55, P1.lampB(t)); G.show(False); V = View(k, at, px); L, hz = lights(t, a, b); L.append(C.lamp((5.1, -3.2, 2.9), I=1.35, R=3.4, hue=0)); hz.append(0); q = platform(V, t, a, b)
    def post(F, inf): q(F, inf); cold(F, 1, coat=.9)
    return G.draw(V, [lens(A1.man(t)), A.sees(t - 2.10)], L, emits(a, b, t), cfgp(hz), t, post, A1.reflection(t))
def sees(u): return two(3.42 + u)
def hide(u):
    """the train arrives as light on his face: beams first, then window after window"""
    t = 4.80 + u * 1.25; a, b = .55, P1.lampB(t); tx = P1.train_x(t); w = A1.wind(t); G.show(True, tx, P1.train_z(t), 0.); V = View(54, (8.10, -4.92, 1.0), (92, 172)); L, hz = lights(t, a, b, tx, head=1.)
    f = max(0, 1 - abs(u - .10) / .14); s_ = (((u - .24) * 3.0) % 1 < .55) * (u > .24); L += [C.lamp((6.6, -3.6, 1.9), I=.55 + 2.2 * f + 2.0 * s_, R=3.8, hue=0, soft=.2), C.lamp((7.2, -6.1, 1.9), I=.50 + 1.7 * f + 1.7 * s_, R=2.6, hue=0, soft=.2, sh=0)]; hz += [0, 0]
    def post(F, inf): cold(F, 0, coat=.95)
    return G.draw(V, [lens(A.hidden(u * 1.45, w), .12)], L, emits(a, b, t, 1.), cfgp(None, .1), t, post)
def slip(u):
    """he is the one in the light and in the middle; the other is already half out of the frame"""
    t = 10.98 + u; a, b = .75, .12; G.show(True, 0., 0., 1.); V = View(27, (4.3, -.1, 0), (106, 200)); L, hz = lights(t, a, b, 0.); L += [C.lamp((3.7, -1.5, 2.4), I=1.9, R=3.0, hue=0, soft=.2), C.lamp((4.1, .9, 2.0), I=1.5, R=2.4, hue=0, soft=.2)]; hz += [0, 0]; q = platform(V, t, a, b, 0., P1.paper(t))
    def post(F, inf): q(F, inf); cold(F, 1, coat=1.05); o = F.face == 100; F.lvl[o] = np.minimum(F.lvl[o] * .74, 3.4)
    return G.draw(V, [lens(A1.man(t)), A.slip(t)], L, emits(a, b, t), cfgp(hz), t, post)
def mask(u):
    k = 1. if u < 1.36 else (0. if 1.36 <= u < 1.42 or u >= 1.48 else 1.)              # the lamp above him catches with the smile: cold fear, then the warm face everybody knows
    G.show(True, 0., 0., 1.); G.cut(train.ROOF, train.NEAR, train.DP, train.DM); S.vis[train.PPOLE] = 0
    for g in (train.GL, train.GLP, train.GLM): S.vis[g] = 0
    L, hz = lights(u, 1., .12, 0., I=1.5); L += [C.lamp((3.2, 1.2, 2.45), I=.95 * (.55 + .25 * sm((u - .25) / .4) + .35 * (1 - k)), R=3.2, hue=0, soft=.2), C.lamp((2.6, 1.45, 2.24), (3.7, 1.45, 2.24), I=.7, R=3.8, hue=0, n=3, soft=.3)]
    V = View(172, (4.30, 1.50, 1.66), (92, 142), e=.8, f=1.25)
    def post(F, inf): none = F.id < 0; F.lvl[none] = 1.5; F.fam[none] = FAM['stone']; F.lvl = np.where(F.id < 100000, np.minimum(F.lvl, 3.1), F.lvl); cold(F, 0, k)
    F = G.draw(V, [A.mask(u)], L, emits(1., .12), dict(amb=.44), u, post); F.idx = F.idx[:, ::-1]; return F                        # looks to the right: now the two portraits face each other
def reverse(t, d=1., k=1.):
    """the carriage of part 1 seen from the double's end"""
    G.show(True, 0., 0., d); G.cut(train.ROOF, train.FAR, G.WALL, G.END, G.CAR2); S.vis[train.PPOLE] = 0; V = View(31, (2.5, 1.45, 0), (100, 214), flip=-1); dl = kf(t, (15.0, 0.), (16.4, .30), (17.75, .34), (18.7, 1.1), (24, 1.1))
    dm = dim_outside(V)
    def post(F, inf): dm(F, inf); cold(F, 1, k)
    L, hz = lights(t, 1., .12, 0., I=1.9); L.append(C.lamp((2.6, 1.45, 2.24), (3.7, 1.45, 2.24), I=dl, R=3.8, hue=0, n=3, soft=.3))
    return G.draw(V, [lens(A1.man(t), .12), lens(A1.double(t), .10)], L, emits(1., .12, t), dict(amb=.30), t, post)
def other_a(u): return reverse(14.62 + u)
def face_y(u):
    P1.S.upload(); F = P1.frame(486 + int(round(u * FPS)), raw=True); G.upload(); return F                    # exactly his own face from part 1
def other_b(u): return reverse(19.62 + u, k=0.)
def chase(u):
    G.show(True, 0., 0., 1.); G.cut(train.ROOF, train.NEAR, train.DP, train.DM); S.vis[train.PPOLE] = 0
    for g in (train.GL, train.GLP, train.GLM): S.vis[g] = 0
    S.vis[train.STUB] = C.CAM; V = View(28, (.3, 1.2, 0), (56, 214)); L, hz = lights(u, 1., .12, 0., I=2.0); L.append(C.lamp((2.6, 1.45, 2.24), (3.7, 1.45, 2.24), I=1.2, R=3.8, hue=0, n=3, soft=.3))
    def post(F, inf): dim_outside(V, .75, 3.4)(F, inf)
    return G.draw(V, [A.flee(u), A.after(u)], L, emits(1., .12), dict(P1.INK, amb=.28), u, post)
def glass(u):
    """from inside: the doors meet, he slides away"""
    t = 22.45 + u; tx = leave(u, .86, 3.0); c = 0. if .60 <= u < .66 or .74 <= u < .84 else 1.; G.show(True, tx, 0., P1.door(t) if t < 23 else 0.); G.cut(train.ROOF, train.FAR, G.WALL, G.END, G.CAR2); S.vis[train.PPOLE] = S.vis[G.POLES] = 0
    V = View(58, (.30 + tx, -.1, 1.0), (74, 176), flip=-1); L, hz = lights(t, 1., .12, tx, c=c, I=1.7); y = A1.man(t); o = A1.double(24.); o['x'] += tx; o['smile'] = 1.
    return G.draw(V, [y, o], L, emits(1., .12, t), dict(amb=.34, chbase=.9), t)
def ride(u):
    """tunnel: the grin falls off, he breathes, the light dies, and the face that comes back is empty"""
    G.show(True, 0., .006 * np.sin(u * 23) + .004 * np.sin(u * 41), 0.); G.cut(train.ROOF, train.NEAR, train.DP, train.DM); S.vis[0] = 0
    for g in (train.GL, train.GLP, train.GLM, train.PPOLE, G.WALL, G.END, G.STAIR, G.NEARW): S.vis[g] = 0
    dark = A.OFF <= u < A.ON; c = 0. if dark else (.35 if 1.74 < u < 1.79 or 1.85 < u < 1.92 or A.ON <= u < A.ON + .04 else 1.); V = View(118, (.50, .44, 1.62), (88, 134), e=.8, f=1.25); V = V.pan(0, int(np.round(.8 * np.sin(u * 17) * (u < 2.9))))
    L, hz = lights(u, 0., 0., 0., c=c, I=1.5); L = L[6:]; L.append(C.lamp((.05, -.05, 2.35), I=1.10 * c, R=2.3, hue=0, soft=.2, sh=0))
    for k in range(-1, 6):                                                # tunnel lamps sweep past outside
        x = 2.6 - (u - .18 - k * .52) * 9.5
        if abs(x) < 3.2: L.append(C.lamp((x, -.9, 2.1), I=1.5 * (1. if not dark else .55), R=2.6, hue=2, soft=.2, sh=0))
    def post(F, inf):
        none = F.id < 0; F.lvl[none] = .9; F.fam[none] = FAM['stone']; F.lvl = np.where(F.id < 100000, F.lvl * .74, F.lvl)
    return G.draw(V, [A.ride(u)], L, emits(0., 0.), dict(amb=.10 if dark else .36, chbase=.55 if dark else .85), u, post)
def out(u):
    """part 1's door shot, but this time someone comes out"""
    u += .36; t = 8.62 + u * 1.25; a, b = 1., .12; G.show(True, 0., 0., P1.door(t)); V = View(25, (0, -1.0, 0), (104, 212)); L, hz = lights(t, a, b, 0.); p = lens(A.out(u))
    return G.draw(V, [p], L, emits(a, b, t), cfgp(hz), t, platform(V, t, a, b, 0., P1.paper(0.)), A.still(p))
LAMP0 = 1.72                                                # here the picture becomes frame 0 of part 1 and runs on from it
def last(u):
    """the train is gone, the lamp dies and strikes again: this is where part 1 began"""
    t = u - LAMP0
    if t > -1e-6: P1.S.upload(); F = P1.frame(int(round(t * FPS)), raw=True); G.upload(); return F
    a = 1. if u < 1.40 else (.15 if u < 1.46 else (.9 if u < 1.52 else P1.lampA(t))); b = .9 if u < 1.46 else P1.lampB(t); tx = -13.6 - VAN * u - .6 * u * u; on = tx > -28; G.show(on, tx if on else 0., .02 * np.sin(u * 40), 0.); w = .9 * np.exp(-((u - .5) / .4) ** 2)
    V = P1.SHOTS[0][3](0.); L, hz = lights(t, a, b, tx if on else None); p = A.last(u, t); s = A.still(p); r = A1.reflection(max(t, 0.)) if u > 1.62 else s
    return G.draw(V, [p], L, emits(a, b, t), cfgp(hz), t, platform(V, t, a, b, w * .5, P1.paper(0.)), r)
def again(u): return pov(u)                                 # the very frames of the meeting: now he is the one under the lamp
def behind(u): return two(2.62 + u)                         # and somebody steps out of the exit
def end(u): return know(u, dark=0. if u < .46 else (.35 if u < .50 else 1.))
SHOTS = [('depart', 1.9, depart), ('alone', 1.5, alone), ('clock', 1.0, clock), ('stairs', 1.9, stairs), ('emerge', 1.1, emerge), ('pov', .8, pov), ('know', 1.2, know), ('sees', .8, sees), ('hide', .9, hide), ('slip', 1.4, slip),
         ('other_a', .9, other_a), ('face_y', .7, face_y), ('mask', 2.3, mask), ('other_b', .9, other_b), ('chase', 1.5, chase), ('glass', 1.5, glass), ('ride', 2.8, ride), ('out', 1.1, out), ('last', 2.0, last), ('again', .7, again), ('behind', .8, behind), ('end', .8, end)]
F0 = {}; N = 0
for nm, d, fn in SHOTS: F0[nm] = N; N += int(round(d * FPS))
CUTS = list(F0.values())
def shot(f): return [s for s in SHOTS if F0[s[0]] <= f][-1]
def frame(f): nm, d, fn = shot(f); return fn((f - F0[nm]) / FPS).idx
def at(name, u): return F0[name] / FPS + u                     # local time -> film seconds, for the soundtrack
