"""Frame pipeline: geometry buffer -> lights -> texture tone -> reflections -> glass -> haze -> outlines -> ramp steps."""
import numpy as np
from . import core as C
from .mats import M, NAMES, TEX, CHARFAM, wet, vn, fbm, H
from .palette import PAL, RAMP, FAM, DARKER, LUM
B4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16. + 1 / 32.
CI = np.array([0, 1, 2])
class Frame: pass

def tone(E): return 1 - np.exp(-1.25 * E)

def shade(S, g, L, A, K, cfg, prims=None, emit=None, hbay=None):
    """returns level (float), family, hue"""
    n = g.n; lvl = np.zeros(n); fam = np.full(n, FAM['void'], int); hue = np.zeros(n, int); em = np.zeros(n, bool)
    amb = cfg.get('amb', .30); f = g.face
    na = np.where(g.nrm[:, 2] > .5, 1.0, np.where(g.nrm[:, 1] < -.5, .78, .52))
    E3 = L[:, :3].copy(); ambE = amb * na * A * np.where((g.pos[:, 0] > 8.65) & (g.pos[:, 1] > -.3) & (g.id >= 0), cfg.get('throat', .30), 1.); E3[:, 0] += ambE; E = E3.sum(1); t = tone(E)
    box = (g.id >= 0) & (g.id < 100000); idx = np.nonzero(box)[0]
    if len(idx):
        b = S.arr[g.id[idx]]; mt = b['mat']; loc = g.pos[idx] - S.off[b['grp']]
        order = np.argsort(mt, kind='stable'); mm, st = np.unique(mt[order], return_index=True)
        for m, s, e in zip(mm, st, list(st[1:]) + [len(order)]):
            k = order[s:e]; ii = idx[k]; dl, fa = TEX[NAMES[m]](loc[k].astype(float), f[ii], K)
            rim = f[ii] >= 6; tt = t[ii]
            lv = .35 + 7.0 * tt * (.62 + .38 * A[ii]) + dl * (.25 + .75 * np.minimum(1, tt * 2.2)); lv = np.where(rim, lv + .8, lv)
            lvl[ii] = lv; fam[ii] = fa
            if NAMES[m] in ('VFRONT', 'CLOCK'): lvl[ii] = dl * cfg.get('vend' if m == M['VFRONT'] else 'clock', 1.); em[ii] = True; hue[ii] = 2 if m == M['CLOCK'] else 0
        if emit:
            for bid, (h, lv) in emit.items():
                q = g.id == bid; lvl[q] = lv; hue[q] = h; em[q] = True; fam[q] = FAM['glow']
    ch = g.id >= 100000
    if ch.any():
        pm = prims['mat'][g.id[ch] - 100000]; fr = np.zeros(ch.sum(), int); dl = np.zeros(ch.sum())
        for m, (fn, o) in CHARFAM.items(): q = pm == m; fr[q] = FAM[fn]; dl[q] = o
        fam[ch] = fr; lvl[ch] = cfg.get('chbase', .9) + 6.4 * t[ch] * (.75 + .25 * A[ch]) + dl
    # hue of the dominant lamp
    s = E3 / (E[:, None] + 1e-6); j = (hbay - .5) * .16 if hbay is not None else 0; hh = np.where(s[:, 2] + j > cfg.get('wth', .46), 2, np.where(s[:, 1] + j > cfg.get('gth', .46), 1, 0)); hue = np.where(em, hue, hh)
    return lvl, fam, hue, em, E3

def render(S, V, lights, chars=None, emit=None, cfg=None, t=0., post=None, mirror=None):
    """chars: list of (prims, sphere). returns Frame with .idx (H,W) palette indices and buffers"""
    cfg = cfg or {}; W, Hh = V.W, V.H; K = V.K; F = Frame(); F.V = V
    S.groups(); prims = C.set_prims(chars or []); larr = C.set_lights(lights)
    org = V.rays(); eps = .35 / V.true
    g = C.gbuffer(org, V.dir, eps); L = C.light(g, cfg.get('wrap', .35)); A = C.ao(g, cfg.get('aor', .55))
    jj, ii = np.mgrid[0:Hh, 0:W]; ax, ay = cfg.get('anchor', (0, 0)); bay = B4[(jj + ay) % 4, (ii + ax) % 4].ravel()
    lvl, fam, hue, em, E3 = shade(S, g, L, A, K, cfg, prims, emit, bay)
    # ---- wet floor: mirror ray, broken into horizontal slivers
    mats = np.full(g.n, -1); q = (g.id >= 0) & (g.id < 100000); mats[q] = S.arr['mat'][g.id[q]]; F.mats = mats
    fl = (mats == M['FLOOR']) & (g.face == 5)
    if cfg.get('wet', 1) and fl.any():
        k = np.nonzero(fl)[0]; x, y = g.pos[k, 0].astype(float), g.pos[k, 1].astype(float); w = wet(x, y); on = w > 0; k = k[on]; w = w[on]; x, y = x[on], y[on]
        rows = (k // W); 
        rip = np.zeros(len(k))
        for (rx, ry, rt) in cfg.get('ripples', ()):              # expanding rings from drips
            a = t - rt
            if 0 < a < 1.6:
                d = np.hypot(x - rx, (y - ry)); rip += np.where(np.abs(d - a * .55) < .9 / K, (1 - a / 1.6), 0)
        jit = np.where(w == 2, .012 * np.sin(rows * 1.7 + t * 1.3 + x * 2), (H(rows, np.floor(x * 1.5), 5) - .5) * .20)
        n2 = np.zeros((len(k), 3), np.float32); d2 = np.empty((len(k), 3), np.float32)
        d2[:, 0] = V.dir[0] + jit + rip * .3; d2[:, 1] = V.dir[1] - jit * .5; d2[:, 2] = 1.0
        o2 = g.pos[k].copy(); o2[:, 2] += .004
        rp = prims if mirror is None else C.set_prims(mirror)
        gr = C.gbuffer(o2, d2, eps * 1.5, mask=C.REF, per=1, tmax=9.); Lr = C.light(gr, cfg.get('wrap', .35))
        lr, fr, hr, er, _ = shade(S, gr, Lr, np.ones(gr.n), K, cfg, rp, emit)
        if mirror is not None: C.set_prims(chars or [])
        hit = gr.id >= 0; base = lvl[k]
        # standing water: dark mirror. damp concrete: only bright things survive as broken streaks
        mir = np.where(hit, lr - .9, 1.2); pud = w == 2
        lvl[k] = np.where(pud, np.maximum(mir, 1.05) + rip * 2.2, base - .35); fam[k] = np.where(pud, np.where(hit, fr, FAM['stone']), fam[k]); hue[k] = np.where(pud & hit, hr, hue[k])
        damp = (~pud) & hit & (lr - 2.3 - gr.pos[:, 2] * .25 > base - .2) & (H(rows, np.floor(k % W / 3), 9) > .35)
        lvl[k] = np.where(damp, np.maximum(lvl[k], np.minimum(lr - 2.3, lvl[k] + 1.8)), lvl[k]); hue[k] = np.where(damp, hr, hue[k])
        edge = np.zeros(g.n, bool); pm = np.zeros(g.n, bool); pm[k[pud]] = True; P2 = pm.reshape(Hh, W); up = np.zeros_like(P2); up[1:] = P2[:-1]; rimm = (~P2 & up) ; kk = np.nonzero(rimm.ravel() & fl)[0]; lvl[kk] += .7
        F.puddle = P2
    if 'clip' in cfg:                                              # hide geometry above the cutaway
        q = cfg['clip'](g.pos, g.face); lvl[q] = 0; fam[q] = FAM['void']; g.id[q] = -1; g.face[q] = -1; g.t[q] = 40.
    # ---- glass
    tg, gi, gp = C.glass(org, V.dir, g.t)
    if 'clip' in cfg: gi[cfg['clip'](gp, None)] = -1
    gm = gi >= 0; F.glass = gm.reshape(Hh, W)
    if gm.any():
        gx = gp[gm, 0].astype(float); gz = gp[gm, 2].astype(float); off = S.off[S.arr['grp'][gi[gm]]][:, 0]
        lvl[gm] -= .25 + cfg.get('gdim', 0.)
        s = np.mod((gx) * .9 + gz * .9 + .25, 2.3); st = (s < .16) | ((s > .26) & (s < .32))         # world-fixed streaks: they slide over a moving train
        lvl[gm] += np.where(st, 1.15, 0); lvl[gm] = np.maximum(lvl[gm], np.where(st, 2.2, 1.0)); fam[gm] = np.where((g.id[gm] < 0) | (lvl[gm] < 1.6), FAM['body'], fam[gm])
    # ---- haze
    if cfg.get('haze'):
        use, gain = cfg['haze']; hz = C.haze(org, V.dir, g.t, use, t0=.5, steps=26, sh=cfg.get('hazesh', 0)); tot = hz.sum(1) * gain; add = np.minimum(tot, 2.4)
        lvl = lvl + np.where(em, 0, add); hd = hz.argmax(1); swap = (add > .9) & ~em; hue = np.where(swap, hd, hue); F.hz = add.reshape(Hh, W)
    F.lvl = lvl.reshape(Hh, W); F.fam = fam.reshape(Hh, W); F.hue = hue.reshape(Hh, W); F.g = g; F.em = em.reshape(Hh, W); F.prims = prims; F.t = g.t.reshape(Hh, W); F.id = g.id.reshape(Hh, W); F.face = g.face.reshape(Hh, W); F.bay = bay.reshape(Hh, W); F.E3 = E3
    if post: post(F)
    edges(F, cfg)
    quant(F, cfg); return F

def _sh(a, dy, dx, fill):
    o = np.full_like(a, fill); h, w = a.shape; o[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = a[max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]; return o
def edges(F, cfg):
    """1px selective line work: lit top edges, dark contact lines behind silhouettes, ink outline around characters"""
    id_, fc, t = F.id, F.face, F.t; ch = id_ >= 100000; box = (id_ >= 0) & ~ch
    d = np.zeros_like(F.lvl)
    dn_id, dn_f, dn_t = _sh(id_, -1, 0, -1), _sh(fc, -1, 0, -1), _sh(t, -1, 0, 99.)
    top = box & (fc == 5) & ~F.em
    # lip: top face whose lower neighbour is another face of the same box
    lip = top & (dn_id == id_) & (dn_f != 5); d[lip] += .75
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nt, ni = _sh(t, dy, dx, 99.), _sh(id_, dy, dx, -1); front = (nt < t - .16) & (ni != id_) & (ni < 100000) & (ni >= 0)
        d[front & ~F.em & ~ch] = np.minimum(d[front & ~F.em & ~ch], -.9)
    if ch.any():                                                   # inner contours: a nearer limb darkens what is behind it
        pt = np.full(id_.shape, -1); pt[ch] = F.prims['part'][id_[ch] - 100000]; gap = cfg.get('ingap', 1.4 / F.V.true)
        grp = np.where(np.isin(pt, (4, 5)), 4, np.where(np.isin(pt, (10, 14, 15)), 10, pt))
        for dy, dx in ((1, 0), (0, 1), (0, -1), (-1, 0)):
            nt, ng = _sh(t, dy, dx, 99.), _sh(grp, dy, dx, -1); q = ch & (ng >= 0) & (ng != grp) & (nt < t - .012 - gap * .5) & (grp != 11); d[q] = -1.25
        if F.V.K < 40:                                             # 1px rim: the head and shoulders always separate from the station
            who = np.where(ch, fc, -1); up = ch & (_sh(who, 1, 0, -1) != who); rt = ch & (_sh(who, 0, -1, -1) != who) & ~up; d[up] = 1.0; d[rt & (d >= 0)] = .55
    F.lvl = F.lvl + d
    F.ink = np.zeros_like(ch)
    if ch.any() and cfg.get('ink', True):
        who = np.where(ch, fc, -1)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nw, nt = _sh(who, dy, dx, -1), _sh(t, dy, dx, 99.); F.ink |= (nw >= 0) & (nw != who) & (nt < t)
        F.ink &= ~F.em
def quant(F, cfg):
    dw = cfg.get('dither', .26 if F.V.K < 60 else .13); lv = np.floor(np.clip(F.lvl + (F.bay - .5) * dw + .0, 0, 7.99)).astype(int)
    ch = F.id >= 100000; lc = np.floor(np.clip(F.lvl + (F.bay - .5) * cfg.get('chdither', .0), 0, 7.99)).astype(int); lv = np.where(ch, lc, lv)
    F.q = lv; F.idx = RAMP[F.fam, F.hue, lv].copy(); F.idx[F.ink] = 0
def rgb(idx): return PAL[idx]
def save(idx, path, z=6):
    from PIL import Image
    Image.fromarray(np.repeat(np.repeat(PAL[idx], z, 0), z, 1)).save(path)
