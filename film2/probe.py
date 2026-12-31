"""trial frames for part 2: python3 -m film2.probe"""
import sys, numpy as np; from PIL import Image
from film import core as C, train, acting, station, fx, shots as P1
from film.man import pose
from film.palette import FAM, PAL
from film.view import View
from film.acting import R
from . import stage as G
def stairs():
    G.show(False); G.cut(G.END); L = []
    zl = 2.4 + 2.2 / G.RUN * G.RISE
    L += [C.lamp((G.X0 + 2.25, G.YB - .3, zl), I=1.9, R=5.2, hue=2), C.lamp((G.XT + 3.1, -6.1, G.ZT + 2.0), I=3.4, R=7.0, hue=1), C.lamp((G.XE - .9, -5.2, 2.7), I=1.6, R=4.5, hue=0)]
    k = 5; x = G.X0 + k * G.RUN + .05; y = -6.05; z = k * G.RISE
    f = lambda i, dx=.15: (G.X0 + i * G.RUN + dx, (i + 1) * G.RISE)
    a, b = f(6), f(3, .10); p = pose(x=x, y=y, z=z, yaw=0., lean=.30, hpitch=-.18, twist=.22, drop=.02, al=(-.75, .16, .9), ar=(.85, .14, 1.25), hem=(-.12, .02), hairw=.02)
    p['feet_world'] = ((a[0], y + .10, a[1] - z, 0., 0.), (b[0] - .02, y - .09, b[1] - z + .05, 0., .75))
    V = View(24, (x, y, z), (62, 226)); e = P1.emits(0.); e[G.ID['stair']] = (2, 7.2)
    return G.draw(V, [p], L, e, dict(wet=0, amb=.34))
def sees():
    t = 2.95; G.show(False); L, hz = P1.lights(t, 'wide'); y = acting.man(t); y['hpitch'] -= .22
    o = pose(x=5.35, y=-4.15, yaw=152 * R, lean=-.10, hpitch=-.16, shrug=.03, twist=.08, al=(-.06, .24, .55), ar=(-.02, .26, .70), fl=(-.02, .12, 0, .1, 0), fr=(-.26, -.10, 0, -.25, .0), hem=(.05, 0.), drop=.03)
    V = View(16.5, (2.7, -2.8, 0), (94, 196)); L.append(C.lamp((5.1, -3.2, 2.9), I=1.1, R=3.4, hue=1)); hz.append(0)
    cfg = dict(P1.INK); cfg.update(haze=(hz, .11), ripples=P1.RIPPLES)
    def post(F, inf):
        for i, v in ((2, 1.), (3, .9)): x, yy = station.LAMPS[i]; fx.halo(F, (x - .66, yy - .08, station.LZ), (x + .66, yy - .08, station.LZ), 1, v)
        fx.rods(F, station.LAMPS, station.LZ)
    e = P1.emits(t); e[G.ID['tube3']] = (1, 7.)
    return G.draw(V, [y, o], L, e, cfg, t, post, acting.reflection(t))
def other_side():
    t = 15.2; G.show(True, 0., 0., 1.); G.cut(train.ROOF, train.FAR, G.WALL, G.END); G.S.vis[train.PPOLE] = 0
    L, hz = P1.lights(t, 'inside'); y = acting.man(t); y['hpitch'] -= .12; o = acting.double(t)
    V = View(31, (2.5, 1.45, 0), (100, 214), flip=-1)
    def post(F, inf):
        p = F.g.pos.reshape(V.H, V.W, 3); out = ((p[..., 1] < train.Y0 - .01) | (p[..., 1] > train.Y1 + .01) | (p[..., 0] > train.X_END + .01) | (F.id < 0)); F.lvl = np.where(out, np.minimum(F.lvl * .6, 2.8), F.lvl)
    return G.draw(V, [y, o], L, P1.emits(t), dict(amb=.30, clip=lambda p, f: p[:, 0] > train.X_END - .08), t, post)
def mask():
    t = 18.6; G.show(True, 0., 0., 1.); G.cut(train.ROOF, train.NEAR, train.DP, train.DM); G.S.vis[train.PPOLE] = 0
    for g in (train.GL, train.GLP, train.GLM): G.S.vis[g] = 0
    L, hz = P1.lights(t, 'faceB'); o = acting.double(t); o.update(hpitch=-.10, brow=.95, eye=1.45, smile=.80, mouth=0., pale=1., tear=.62, shrug=.02)
    V = View(172, (4.30, 1.50, 1.66), (92, 142), e=.8, f=1.25); L.append(C.lamp((3.2, 1.2, 2.45), I=.95, R=3.2, hue=0, soft=.2))
    def post(F, inf):
        none = F.id < 0; F.lvl[none] = 1.5; F.fam[none] = FAM['stone']; F.lvl = np.where(F.id < 100000, np.minimum(F.lvl, 3.1), F.lvl)
    return G.draw(V, [o], L, P1.emits(t), dict(amb=.44), t, post)
if __name__ == '__main__':
    fs = dict(stairs=stairs, sees=sees, other=other_side, mask=mask); pick = sys.argv[1].split(',') if len(sys.argv) > 1 else list(fs)
    ims = [np.repeat(np.repeat(PAL[fs[k]().idx], 3, 0), 3, 1) for k in pick]
    Image.fromarray(np.concatenate([np.pad(i, ((0, 0), (0, 8), (0, 0)), constant_values=70) for i in ims], 1)[:, :-8]).save('out/probe2.png')
