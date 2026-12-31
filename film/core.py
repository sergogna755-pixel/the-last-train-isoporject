"""ctypes bridge to engine/core.c + scene containers."""
import ctypes, os, numpy as np
_l = ctypes.CDLL(os.path.join(os.path.dirname(__file__), '..', 'engine', 'core.so'))
BOX = np.dtype([('lo', 'f4', 3), ('hi', 'f4', 3), ('mat', 'i4'), ('grp', 'i4'), ('flags', 'i4'), ('hole', 'i4'), ('h', 'f4', 6)])
PRIM = np.dtype([('type', 'i4'), ('mat', 'i4'), ('part', 'i4'), ('grp', 'i4'), ('op', 'i4'), ('ch', 'i4'), ('k', 'f4'), ('ra', 'f4'), ('rb', 'f4'), ('pad', 'f4'), ('a', 'f4', 3), ('b', 'f4', 3), ('R', 'f4', 9)])
LIGHT = np.dtype([('p', 'f4', 3), ('q', 'f4', 3), ('I', 'f4'), ('R', 'f4'), ('hue', 'i4'), ('type', 'i4'), ('dir', 'f4', 3), ('c0', 'f4'), ('c1', 'f4'), ('soft', 'f4'), ('n', 'i4'), ('sh', 'i4')])
assert (BOX.itemsize, PRIM.itemsize, LIGHT.itemsize) == (_l.sizes(0), _l.sizes(1), _l.sizes(2))
CAM, SHD, REF, GLS = 1, 2, 4, 8
ALL = CAM | SHD | REF
def _p(a): return a.ctypes.data_as(ctypes.c_void_p)
_f = ctypes.c_float

class Scene:
    def __init__(s): s.b = []; s.off = np.zeros((64, 3), np.float32); s.vis = np.full(64, 15, np.int32)
    def box(s, x0, y0, z0, x1, y1, z1, mat, grp=0, flags=ALL, hole=0, h=()):
        hh = list(h) + [0] * (6 - len(h))
        s.b.append(((min(x0, x1), min(y0, y1), min(z0, z1)), (max(x0, x1), max(y0, y1), max(z0, z1)), mat, grp, flags, hole, hh)); return len(s.b) - 1
    def freeze(s): s.arr = np.array(s.b, BOX); return s
    def upload(s): _l.set_boxes(_p(s.arr), len(s.arr))
    def groups(s): _l.set_groups(_p(s.off), _p(s.vis))

def set_prims(prims_by_char):
    allp, sph, rng = [], np.zeros((8, 4), np.float32), np.zeros((8, 2), np.int32); k = 0
    for c, (pr, sp) in enumerate(prims_by_char):
        allp.append(pr); rng[c] = (k, k + len(pr)); sph[c] = sp; k += len(pr)
    a = np.concatenate(allp) if allp else np.zeros(1, PRIM)
    _l.set_prims(_p(a), k, _p(sph[:max(1, len(allp))].copy()), _p(rng[:max(1, len(allp))].copy()), len(allp)); return a

def set_lights(ls):
    a = np.zeros(max(1, len(ls)), LIGHT)
    for i, l in enumerate(ls):
        for k, v in l.items():
            if k in LIGHT.names: a[i][k] = v
    _l.set_lights(_p(a), len(ls)); return a

def lamp(p, q=None, I=1., R=6., hue=0, n=1, sh=1, soft=.25, **kw):
    return dict(p=p, q=p if q is None else q, I=I, R=R, hue=hue, type=0, n=n, sh=sh, soft=soft, **kw)
def spot(p, dir, I=1., R=10., hue=2, a0=.75, a1=.95, sh=1, soft=.05, **kw):
    d = np.array(dir, float); d /= np.linalg.norm(d)
    return dict(p=p, q=p, I=I, R=R, hue=hue, type=1, dir=d, c0=a0, c1=a1, n=1, sh=sh, soft=soft, **kw)

class GB: pass
def gbuffer(org, dir, eps, mask=CAM, chars=1, tmax=40., per=0):
    n = len(org); g = GB(); g.n = n; g.pos = np.zeros((n, 3), np.float32); g.nrm = np.zeros((n, 3), np.float32)
    g.id = np.zeros(n, np.int32); g.face = np.zeros(n, np.int32); g.t = np.zeros(n, np.float32)
    d = np.ascontiguousarray(dir, np.float32); o = np.ascontiguousarray(org, np.float32)
    _l.gbuffer(_p(o), _p(d), per, n, _f(eps), mask, chars, _f(tmax), _p(g.pos), _p(g.nrm), _p(g.id), _p(g.face), _p(g.t)); return g
def glass(org, dir, tlim):
    n = len(org); t = np.zeros(n, np.float32); i = np.zeros(n, np.int32); p = np.zeros((n, 3), np.float32)
    o = np.ascontiguousarray(org, np.float32); d = np.ascontiguousarray(dir, np.float32); tl = np.ascontiguousarray(tlim, np.float32)
    _l.glass(_p(o), _p(d), n, _p(tl), _p(t), _p(i), _p(p)); return t, i, p
def light(g, wrap=.35, selfsh=1):
    o = np.zeros((g.n, 4), np.float32); _l.light(_p(g.pos), _p(g.nrm), _p(g.id), _p(g.face), g.n, _f(wrap), selfsh, _p(o)); return o
def ao(g, r=.6):
    o = np.zeros(g.n, np.float32); _l.ao(_p(g.pos), _p(g.nrm), _p(g.id), g.n, _f(r), _p(o)); return o
def haze(org, dir, tlim, use, t0=0., steps=28, sh=0):
    n = len(org); o = np.zeros((n, 4), np.float32); u = np.array(use, np.int32); od = np.ascontiguousarray(org, np.float32); d = np.ascontiguousarray(dir, np.float32); tl = np.ascontiguousarray(tlim, np.float32)
    _l.haze(_p(od), _p(d), _p(tl), n, _p(u), _f(t0), steps, sh, _p(o)); return o
