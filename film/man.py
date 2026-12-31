"""One rig, one model. The protagonist and the double are both built by build(pose): the only thing that ever differs is the pose.
Skeleton in metres (height 1.80). Local frame: x forward, y left, z up."""
import numpy as np
from .core import PRIM
from .mats import M
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])      # + pitches forward/down
def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
HIP, KNEE_L, SHIN_L, UARM, FARM = .925, .435, .425, .285, .255
DEF = dict(x=0., y=0., z=0., yaw=0., drop=0., sway=0., lean=0., roll=0., twist=0., hyaw=0., hpitch=0., hroll=0., shrug=0., chest=0.,
           fl=(0., .10, 0., 0., 0.), fr=(0., -.10, 0., 0., 0.),          # feet: world-relative (fwd, left, up, yaw, pitch) unless 'feet_world'
           al=(0.08, .10, .18), ar=(0.08, .10, .18),                      # arm: swing(fwd), abduction, elbow bend
           hl=None, hr=None,                                              # hand IK target in torso-local metres
           hem=(0., 0.), hairw=0., brow=0., eye=1., gaze=(0., 0.), smile=0., mouth=0., pale=0.)
def pose(**k): p = dict(DEF); p.update(k); return p
def mix(a, b, u):
    o = {}
    for k in a:
        va, vb = a[k], b.get(k, a[k])
        if va is None or vb is None: o[k] = vb if u > .5 else va
        elif isinstance(va, tuple): o[k] = tuple(p * (1 - u) + q * u for p, q in zip(va, vb))
        else: o[k] = va * (1 - u) + vb * u
    return o
def _ik(h, a, l1, l2, pole):
    d = a - h; L = np.linalg.norm(d); L = min(L, (l1 + l2) * .999); u = d / (np.linalg.norm(d) + 1e-9)
    c = (l1 * l1 + L * L - l2 * l2) / (2 * l1 * L); c = np.clip(c, -1, 1); q = pole - u * (pole @ u); q /= np.linalg.norm(q) + 1e-9
    k = h + u * l1 * c + q * l1 * np.sqrt(1 - c * c); return k, h + u * L
class _B:
    def __init__(s, ch): s.p = []; s.ch = ch; s.g = -1
    def grp(s): s.g += 1; return s
    def cone(s, a, b, ra, rb, mat, part=0, k=0., op=0): s.p.append((0, M[mat], part, s.g, op, s.ch, k, ra, rb, 0, a, b, np.eye(3).ravel()))
    def ell(s, c, r, R, mat, part=0, k=0., op=0): s.p.append((1, M[mat], part, s.g, op, s.ch, k, 0, 0, 0, c, r, R.ravel()))
    def rbox(s, c, h, r, R, mat, part=0, k=0., op=0): s.p.append((2, M[mat], part, s.g, op, s.ch, k, r, 0, 0, c, h, R.ravel()))
HEAD_PARTS = dict(face=10, hair=11, neck=12)
HS = 1.17        # head scale: slightly stylised so the head stays 6-7 px in wide shots
def build(P, ch=0):
    """pose -> (prims, bounding sphere, info for face painting)"""
    B = _B(ch); W = np.array([P['x'], P['y'], P['z']]); Y = rz(P['yaw'])
    feetw = 'feet_world' in P
    root = W + np.array([0, 0, HIP - P['drop']]) + Y @ np.array([0, P['sway'], 0])
    T = Y @ rz(P['twist']) @ ry(P['lean']) @ rx(P['roll'])                     # torso frame
    Tp = Y @ rz(P['twist'] * .35) @ ry(P['lean'] * .35) @ rx(P['roll'] * .4)   # pelvis frame
    chest = root + T @ np.array([.0 + P['chest'] * .5, 0, .36]); neck = root + T @ np.array([-.005 + P['chest'], 0, .575])
    # ---- legs
    knees = []; 
    for s, key in ((1, 'fl'), (-1, 'fr')):
        hip = root + Tp @ np.array([0, s * .095, -.02])
        if feetw: fx, fy, fz, fyaw, fp = P['feet_world'][0 if s > 0 else 1]; F = rz(fyaw) @ ry(fp); base = np.array([fx, fy, fz + W[2]])
        else: a, l, up, fyaw, fp = P[key]; F = Y @ rz(fyaw) @ ry(fp); base = W + Y @ np.array([a, l, 0]) + np.array([0, 0, up])
        ank = base + np.array([0, 0, .085]) + F @ np.array([-.02, 0, .0]) + np.array([0, 0, max(0, fp) * .16]); pole = F @ np.array([1., 0, 0]) + Y @ np.array([.3, s * .10, 0]); pole[2] = 0
        kn, an = _ik(hip, ank, KNEE_L, SHIN_L, pole); knees.append(kn)
        B.grp(); B.cone(hip, kn, .088, .064, 'TROU', 1, .0); B.cone(kn, an, .064, .056, 'TROU', 2, .03)
        B.grp(); B.ell(an + F @ np.array([.065, 0, -.038]), (.145, .056, .050), F, 'SHOE', 3); B.cone(an + F @ np.array([-.035, 0, -.03]), an + F @ np.array([.02, 0, -.02]), .052, .05, 'SHOE', 3, .03)
    # ---- coat: chest, waist, skirt following the thighs, hem lagging behind
    B.grp(); sh = P['shrug']
    B.ell(chest + T @ np.array([0, 0, .02]), (.122, .182, .215), T, 'COAT', 4, .0); B.ell(root + T @ np.array([.0, 0, .16]), (.116, .152, .22), T, 'COAT', 4, .08)
    for s in (1, -1): B.cone(chest + T @ np.array([-.005, s * .06, .165 + sh * .3]), chest + T @ np.array([-.005, s * .145, .118 + sh]), .064, .062, 'COAT', 4, .06)
    hem = Y @ np.array([P['hem'][0], P['hem'][1], 0]); mid = (knees[0] + knees[1]) / 2
    sk = root * .35 + np.array([mid[0], mid[1], root[2] - .34]) * .65 + hem * .6; B.ell(root + np.array([0, 0, -.05]), (.128, .156, .20), Tp, 'COAT', 5, .08)
    for kn, s in zip(knees, (1, -1)):
        lo = np.array([kn[0], kn[1], root[2] - .37]) * .62 + (root + Tp @ np.array([0, s * .10, -.37])) * .38 + hem
        B.cone(root + Tp @ np.array([0, s * .072, -.03]), lo, .094, .104, 'COAT', 5, .07); B.cone(root + Tp @ np.array([-.03, 0, -.03]), lo * .5 + sk * .5 + Y @ np.array([-.04, 0, -.02]), .092, .10, 'COAT', 5, .07)
    B.rbox(np.array([sk[0], sk[1], root[2] - .72]) , (.6, .6, .245), .0, np.eye(3), 'COAT', 5, .012, 1)      # flat hem cut
    # ---- arms
    hands = []
    for s, a, ht in ((1, P['al'], P['hl']), (-1, P['ar'], P['hr'])):
        S = chest + T @ np.array([-.005, s * .180, .105 + sh])
        if ht is not None: E, Hn = _ik(S, chest + T @ np.array(ht), UARM, FARM, T @ np.array([-.35, s * .55, -.8]))
        else:
            sw, ab, el = a; d = T @ np.array([np.sin(sw), s * np.sin(ab), -np.cos(sw) * np.cos(ab)]); d /= np.linalg.norm(d); E = S + d * UARM
            d2 = T @ np.array([np.sin(sw + el), s * np.sin(ab * .3), -np.cos(sw + el)]); d2 /= np.linalg.norm(d2); Hn = E + d2 * FARM
        B.grp(); B.cone(S, E, .058, .050, 'COAT', 6 if s > 0 else 7); B.cone(E, Hn, .051, .047, 'COAT', 6 if s > 0 else 7, .025)
        u = (Hn - E) / (np.linalg.norm(Hn - E) + 1e-9); B.grp(); B.cone(Hn + u * .015, Hn + u * .075, .040, .036, 'SKIN', 8); hands.append(Hn + u * .05)
        if s > 0: B.grp(); B.cone(Hn - u * .005, Hn + u * .012, .047, .047, 'WATCH', 9)
    # ---- neck, collar, head
    Hd = Y @ rz(P['twist'] * .6 + P['hyaw']) @ ry(P['hpitch'] + P['lean'] * .5) @ rx(P['hroll']); piv = neck + np.array([0, 0, .012]) + T @ np.array([.0, 0, sh * .15])
    hc = piv + Hd @ np.array([.030, 0, .142])                                    # head centre
    B.grp(); B.cone(neck + T @ np.array([-.01, 0, -.09]), piv + Hd @ np.array([-.012, 0, .06]), .062, .056, 'SKIN', 12)
    B.grp(); up = sh * .2                                                         # raised collar: four panels around the neck, open at the front
    for (x0, y0, x1, y1, z1, r) in ((-.052, .028, -.074, .030, .052, .030), (-.052, -.028, -.074, -.030, .052, .030), (-.020, .070, -.030, .084, .040, .026), (-.020, -.070, -.030, -.084, .040, .026), (.030, .066, .036, .074, .004, .024), (.030, -.066, .036, -.074, .004, .024)):
        B.cone(neck + T @ np.array([x0, y0, -.075]), neck + T @ np.array([x1, y1, z1 + up]), r + .014, r * .72, 'COLLAR', 13, .022)
    h = lambda x, y, z: hc + Hd @ np.array([x, y, z]) * HS; n0 = len(B.p)
    B.grp()                                                                       # skull, jaw, nose, ears
    B.ell(h(-.008, 0, .022), (.108, .089, .112), Hd, 'SKIN', 10); B.ell(h(.020, 0, -.045), (.078, .070, .092), Hd, 'SKIN', 10, .05)
    B.ell(h(.052, 0, -.108), (.040, .040, .030), Hd, 'SKIN', 10, .045)            # chin
    for s in (1, -1): B.ell(h(.052, s * .043, -.022), (.036, .030, .026), Hd, 'SKIN', 10, .035)     # cheekbones
    B.ell(h(.078, 0, .032), (.026, .066, .016), Hd, 'SKIN', 10, .03)              # brow ridge
    for s in (1, -1): B.ell(h(.101, s * .036, .004), (.026, .024, .017), Hd, 'SKIN', 10, .022, 1)   # eye sockets
    B.cone(h(.088, 0, .022), h(.116, 0, -.030), .010, .0165, 'SKIN', 14, .018); 
    for s in (1, -1): B.ell(h(.100, s * .014, -.036), (.012, .010, .009), Hd, 'SKIN', 14, .010)
    B.ell(h(.086, 0, -.066), (.018, .032, .013), Hd, 'SKIN', 10, .016)            # lips volume
    for s in (1, -1): B.ell(h(-.008, s * .091, -.006), (.020, .010, .030), Hd, 'SKIN', 15, .006)
    w = P['hairw']; B.grp()                                                       # hair: cap minus face, volume swept off a side part, short back and sides
    B.ell(h(-.018, 0, .036), (.118, .099, .118), Hd, 'HAIR', 11); B.ell(h(-.050, 0, -.022), (.076, .090, .084), Hd, 'HAIR', 11, .03)
    B.ell(h(.012, -.012, .104), (.088, .076, .052), Hd @ rx(.16), 'HAIR', 11, .045); B.ell(h(-.060, .008, .088), (.070, .070, .052), Hd, 'HAIR', 11, .04)
    B.rbox(h(.130, 0, -.070), (.098, .13, .128), .02, Hd @ ry(-.16), 'HAIR', 11, .012, 1)
    B.grp()                                                                       # fringe: thick locks falling to one side
    for (y, z, y2, z2, r) in ((.050, .112, .078, .052, .024), (.026, .124, .056, .066, .027), (.000, .128, .024, .074, .028), (-.026, .124, -.010, .078, .027), (-.050, .112, -.044, .072, .025), (-.066, .092, -.074, .046, .021)):
        B.cone(h(.050, y, z - .006), h(.092 - abs(y2) * .30, y2 + w * .3, z2 + .012), r, r * .58, 'HAIR', 11, .016)
    for s in (1, -1): B.cone(h(.028, s * .087, .05), h(.036, s * .087, -.004), .014, .008, 'HAIR', 11, .02)   # sideburns
    B.grp()
    for (x, y, z, dx, dy, dz, r) in ((-.085, .025, .092, -.030, .018, -.004, .024), (-.100, -.03, .05, -.022, -.012, -.016, .024), (-.100, .02, -.03, -.016, .008, -.032, .024)):
        B.cone(h(x, y, z), h(x + dx, y + dy + w * .4, z + dz), r, .010, 'HAIR', 11, .03)
    for k in range(n0, len(B.p)):                                                 # apply head scale to all sizes
        q = list(B.p[k]); q[6] *= HS; q[7] *= HS; q[8] *= HS
        if q[0] != 0: q[11] = tuple(v * HS for v in q[11])
        B.p[k] = tuple(q)
    a = np.array([tuple(q) for q in B.p], PRIM); c = (hc + W * np.array([1, 1, 1])) / 2; c = np.array([W[0] * .5 + hc[0] * .5, W[1] * .5 + hc[1] * .5, W[2] + .92]); 
    info = dict(T=T, neck=neck, hs=HS, R=Hd, c=hc, P=P, hands=hands, root=root, chest=chest)
    return a, (c[0], c[1], c[2], 1.15), info
