"""Facial features painted in head-local coordinates (metres) on top of the lit skin. Scale-independent; below ~26 px heads only eyes survive."""
import numpy as np
from .palette import FAM
from .mats import H
def paint(F, infos):
    """modifies F.lvl / F.fam for every visible head. infos: {char: info}"""
    g = F.g; V = F.V; Hh, W = F.lvl.shape; lvl = F.lvl.ravel(); fam = F.fam.ravel(); fc = F.face.ravel(); idf = F.id.ravel(); px = 1 / V.true / 1.17
    for c, inf in infos.items():
        sel = np.nonzero((fc == 100 + c) & (idf >= 100000))[0]
        if not len(sel): continue
        pr = F.prims[idf[sel] - 100000]; part = pr['part']; P = inf['P']
        q = (g.pos[sel].astype(float) - inf['c']) @ inf['R'] / inf['hs']; X, Y, Z = q.T
        coat(F, inf, sel, part, lvl, fam, V)
        head = np.isin(part, (10, 14, 15)); front = X > .045
        r_px = .10 * V.true
        if r_px < 5.0:                                            # tiny head: a single dark pixel per eye, only when it faces the lens
            for s in (1, -1):
                p = inf['c'] + inf['R'] @ (np.array([.098, s * .036, .000]) * inf['hs']); fwd = inf['R'][:, 0]
                if fwd @ np.array([-V.dir[0], -V.dir[1], 1.0]) < .18: continue
                u, v = V.project(p); j, i = int(np.floor(v)), int(np.floor(u))
                if 0 <= i < W and 0 <= j < Hh and fc[j * W + i] == 100 + c: lvl[j * W + i] = 0; fam[j * W + i] = FAM['hair']
            continue
        k = sel; m = head & front
        # hair strands (parted combing lines)
        hr = part == 11
        if hr.any() and V.true > 90:
            ang = np.arctan2(Y - .012, X + .055); rr = np.hypot(Y - .012, X + .055) + np.maximum(0, .10 - Z) * .6      # strands radiate from the crown
            nb = np.floor(ang * 11 + 1.1 * np.sin(rr * 26 + np.floor(ang * 3) * 2)); st = H(nb, np.floor(rr * 7 + H(nb, 1, 2) * 3), 3); lvl[k[hr]] += np.where(st[hr] > .80, .8, np.where(st[hr] < .20, -.75, 0)) * np.clip(lvl[k[hr]] * .5, .3, 1)
        # sockets and lids
        ey = P['eye']; gz = P['gaze']; br = P['brow']; big = V.true > 60
        for s in (1, -1):
            u = (Y * s - .0365); v = Z - .003
            sock = m & (np.abs(u) < .027) & (np.abs(v) < .018); lvl[k[sock]] -= .55 if big else 0
            hw = .0205; top = .0105 * ey * np.sqrt(np.clip(1 - (u / hw) ** 2, 0, 1)) + .0006; bot = -.0075 * min(1.1, ey) * np.sqrt(np.clip(1 - (u / hw) ** 2, 0, 1))
            eye = m & (np.abs(u) < hw) & (v < top) & (v > bot); lid = m & (np.abs(u) < hw + px * .5) & (v >= top) & (v < top + max(px * 1.05, .0028)) 
            if ey > .12:
                fam[k[eye]] = FAM['eye']; shade = np.clip(lvl[k[eye]] * .62 + 2.0, .6, 6.6) - np.where(v[eye] > top[eye] - px * 1.1, .9, 0); lvl[k[eye]] = shade
                iu = Y * s - .0365 - gz[0] * s * .008; iv = v - .0015 - gz[1] * .004; ri = .0088 if big else .008
                iris = eye & (iu ** 2 + iv ** 2 < ri ** 2); fam[k[iris]] = FAM['hair']; lvl[k[iris]] = 1.9 if big else .6
                pup = eye & (iu ** 2 + iv ** 2 < (ri * (.62 - .22 * P['pale'])) ** 2); lvl[k[pup]] = 0
                if V.true > 170: gl = eye & (np.abs(iu * s + .0035) < px * .55) & (np.abs(iv - .0035) < px * .55); fam[k[gl]] = FAM['eye']; lvl[k[gl]] = 7
            fam[k[lid]] = FAM['hair']; lvl[k[lid]] = .6
            low = m & (np.abs(u) < hw * .9) & (v <= bot) & (v > bot - px * 1.05); lvl[k[low]] -= .8
            bag = m & (np.abs(u) < hw * .85) & (np.abs(v + .0165 + .1 * u * u / .02) < px * .55); lvl[k[bag]] -= .6 if big else 0
            # eyebrow: raised & inner end up = fear; level = calm
            bz = .0275 + .010 * br + (-u) * (.42 * br) * 1.0 - 6.0 * np.maximum(u, 0) ** 2 * 1.4; bw = max(px * .8, .0036)
            brow = (part == 10) & (X > .03) & (u > -.024) & (u < .027) & (np.abs(Z - .003 - bz) < bw * np.where(u > .012, .75, 1)); fam[k[brow]] = FAM['hair']; lvl[k[brow]] = np.clip(lvl[k[brow]] * .35, .8, 2.4)
        # nose: under-shadow and nostrils
        ns = m & (np.abs(Y) < .017) & (Z < -.040) & (Z > -.047); lvl[k[ns]] -= .9
        for s in (1, -1): no = m & (np.abs(Y - s * .0085) < max(px * .7, .003)) & (np.abs(Z + .0425) < max(px * .6, .0026)); lvl[k[no]] = 1.0 if big else lvl[k[no]]
        # mouth
        sm = P['smile']; mo = P['mouth']; wd = max(0., (sm - .62) / .38); hw = .0225 + .0115 * sm + .0070 * wd - .0050 * mo; cz = -.0685 + .001 * sm; un = np.clip(np.abs(Y) / hw, 0, 1.3)
        curve = cz + (.0135 * sm + .0040 * wd) * un ** 2.4 - .0008 * (1 - un) * (sm > 0) - (.0022 * (sm <= 0) + .0085 * mo) * un ** 2; inside = m & (un <= 1.0)
        op = (.0008 + .012 * mo + .0052 * max(0, sm - .45) / .55 * (sm > .45) + .0048 * wd) * np.sqrt(np.clip(1 - un ** 2.2, 0, 1)); th = max(px * .52, .0011)
        gap = inside & (np.abs(Z - curve) < np.maximum(op, th)); fam[k[gap]] = FAM['mouth']; lvl[k[gap]] = 1.0
        if sm > .55 and V.true > 110:
            te = inside & (Z - curve < op - px * 1.05) & (Z - curve > -np.maximum(op - px * .95, 0)) & (un < .84); fam[k[te]] = FAM['eye']; lvl[k[te]] = 4.6 - 2.4 * un[te] ** 2; sp = te & (np.mod(np.abs(Y) + .0001, .0074) < px * .8); lvl[k[sp]] -= 1.1
        if mo > .3 and V.true > 110: te = inside & (Z - curve < op - px * .2) & (Z - curve > op * .45) & (un < .7); fam[k[te]] = FAM['eye']; lvl[k[te]] = 3.4
        lip = inside & (Z - curve < -np.maximum(op, th)) & (Z - curve > -np.maximum(op, th) - max(px, .0045)) & (un < .72); lvl[k[lip]] -= .45
        und = m & (np.abs(Y) < .016) & (np.abs(Z - (cz - .0165)) < px * .7); lvl[k[und]] -= .55
        if sm > .05:                                              # smile lifts the cheeks: corner ticks and nasolabial folds
            for s in (1, -1):
                cor = m & (np.abs(Y * s - hw - .0015) < px * .7) & (np.abs(Z - cz - .0135 * sm) < .0045 * (.6 + sm)); lvl[k[cor]] -= 1.2 * min(1, sm * 1.6)
                t = np.clip((Z + .066) / .032, 0, 1); fold = m & (Z > -.066) & (Z < -.034) & (np.abs(Y * s - (.035 + .008 * sm) + .016 * t) < px * .6); lvl[k[fold]] -= 1.0 * min(1, sm * 1.3)
    F.lvl = lvl.reshape(Hh, W); F.fam = fam.reshape(Hh, W)

def coat(F, inf, sel, part, lvl, fam, V):
    """tailoring: open collar with dark sweater, lapels, placket, buttons, pockets, back seam. Only what the scale can carry."""
    px = 1 / V.true; g = F.g; q = (g.pos[sel].astype(float) - inf['chest']) @ inf['T']; X, Y, Z = q.T; k = sel
    body = np.isin(part, (4, 5)); fr = body & (X > .02); bk = body & (X < -.02); lw = max(px * .55, .003)
    v = np.clip((Z + .06) / .26, 0, 1)
    vee = fr & (Z > -.06) & (np.abs(Y) < .062 * v); fam[k[vee]] = FAM['cloth']; lvl[k[vee]] = np.clip(lvl[k[vee]] * .55, .6, 3.2)
    if V.true < 28: return
    lap = fr & (Z > -.08) & (np.abs(np.abs(Y) - .062 * v) < lw) & ~vee; lvl[k[lap]] -= 1.1
    if V.true > 60:
        l2 = fr & (Z > -.04) & (np.abs(np.abs(Y) - .062 * v - .045 * np.sin(v * 2.6)) < lw); lvl[k[l2]] -= .9
    pl = fr & (Z < -.06) & (np.abs(Y - .014) < lw); lvl[k[pl]] -= .9
    for z in (-.13, -.27, -.41):
        b = fr & (np.abs(Y + .018) < max(px * .6, .009)) & (np.abs(Z - z) < max(px * .8, .009)); lvl[k[b]] = np.minimum(lvl[k[b]], 1.4)
    for s in (1, -1):
        po = fr & (np.abs(Y - s * .098) < .045) & (np.abs(Z + .40 + .05 * (Y * s - .098)) < lw * 1.2); lvl[k[po]] -= 1.0
    seam = bk & (np.abs(Y) < lw) & (Z < .12); lvl[k[seam]] -= .8
    belt = bk & (np.abs(Z + .20) < lw * 1.3) & (np.abs(Y) < .085); lvl[k[belt]] -= .9
