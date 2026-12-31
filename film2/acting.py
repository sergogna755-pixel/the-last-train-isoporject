"""Part 2 performance. HE is the man left on the platform; THE OTHER is him a few minutes earlier and simply replays part 1.
All walks are footstep driven like in part 1. Times are local to the shot (seconds)."""
import numpy as np
from film import acting as A1
from film.acting import R, sm, kf, osc, Walk, stance, st
from film.man import pose
from .stage import X0, RUN, RISE, ZT, NS, stair_z
Z = lambda x: np.clip((x - X0) / RUN * RISE + RISE * .5, 0, ZT)
class Stairs(Walk):
    """same planted-foot walk, but every foot lands on its own step"""
    def bz(s, t): return float(Z((Walk.foot(s, 0, t, True, .10)[0] + Walk.foot(s, 1, t, True, .10)[0]) / 2))
    def foot(s, i, t, ease=True, spread=0.):
        x, y, lift, w, pit, u = Walk.foot(s, i, t, ease, spread); tr = s.tr[i]; cur = tr[0]; z = stair_z(cur[2])
        for nx in tr[1:]:
            if t >= nx[1]: cur = nx; z = stair_z(cur[2]); continue
            if t > nx[0]: z = z + (stair_z(nx[2]) - z) * sm(min(1, (t - nx[0]) / (nx[1] - nx[0]) * 1.7))
            break
        return x, y, z + lift - s.bz(t), w, pit, u
    def pose(s, t, **ov): p = Walk.pose(s, t, **ov); p['z'] = s.bz(t); return p
def run(p, elbow=1.15, k=1.25):
    """arms of a runner: bent elbows, bigger swing"""
    for a in ('al', 'ar'): sw, ab, el = p[a]; p[a] = (sw * k, ab + .04, elbow + .25 * sw)
    return p
# ---------------------------------------------------------------- alone on the platform (starts from his last pose in part 1)
def follow(u):
    """window shot: the head goes after the leaving face"""
    p = A1.man(23.97 + u); p['hyaw'] = kf(u, (.55, 0.), (1.30, 40 * R)); p['twist'] = kf(u, (.85, 0.), (1.6, 12 * R)); return p
def alone(u, w):
    p = A1.man(24.); br = np.sin(2 * np.pi * u / 1.5)
    p['hyaw'] = kf(u, (0, 62), (.7, 66), (1.05, 40), (1.18, 30), (1.55, -86)) * R; p['twist'] = kf(u, (0, 20), (.8, 20), (1.25, 0), (1.75, -26)) * R
    p['hpitch'] = kf(u, (.6, -.16), (1.0, .10), (1.25, .06), (1.6, -.30)); p['shrug'] = kf(u, (.55, .045), (.95, -.012), (1.3, .0)) + br * .006; p['drop'] += kf(u, (.55, 0), (.95, .02), (1.4, .006))
    p['hem'] = (0., w * (.10 + .03 * np.sin(u * 19))); p['hairw'] = w * .07; return p
# ---------------------------------------------------------------- stairs: two steps at a stride
Y0 = -6.05
def _stairs():
    s = []; t = .02
    for i, k in enumerate((2, 4, 6, 8, 10, 12, 14)): s.append(('R' if i % 2 else 'L', t, t + .37, X0 + k * RUN + .13, Y0 + (-.09 if i % 2 else .09), 0, .10)); t += .272
    return s
SW = Stairs(((X0 - .02 + .13 - 2 * RUN * .5, Y0 + .09, 0), (X0 + 0 * RUN + .13, Y0 - .09, 0)), _stairs())
def climb(u): p = SW.pose(u, lean=.20, hpitch=-.22, shrug=.012); p['hem'] = (-.13 + .03 * np.sin(u * 21), .02 * np.sin(u * 11.5)); p['hairw'] = .02 * np.sin(u * 23); return run(p)
# ---------------------------------------------------------------- out of the same exit
E0 = (10.05, -6.10, 180)
EW = Walk(stance(*E0), [st('L', -.10, .24, 9.35, -6.1, 180, .08, fwd=.10), st('R', .16, .50, 8.70, -6.05, 178, .08, fwd=.10), st('L', .43, .80, 8.05, -5.95, 172, .07, fwd=.08), st('R', .76, 1.10, 7.75, -5.80, 160, .05, fwd=.05), st('L', 1.10, 1.36, 7.70, -5.78, 156, .03)])
def emerge(u):
    p = EW.pose(u, lean=kf(u, (.5, .12), (.95, -.10), (1.25, .10), (1.6, .05)), shrug=.012 * np.sin(u * 15) * sm((u - .9) / .3), hyaw=kf(u, (.55, 0), (.90, -46), (1.28, -44), (1.52, -4)) * R, hpitch=kf(u, (.5, .02), (.9, -.26), (1.28, -.24), (1.5, -.06)))
    p['eye'] = 1.35; p['brow'] = .8; return run(p, kf(u, (.7, 1.1), (1.3, .35)), 1.1)
# ---------------------------------------------------------------- he sees himself, backs away
SEE = Walk(stance(6.45, -4.80, 152), [st('L', -.05, .38, 5.98, -4.52, 152, .05), st('R', .34, .80, 5.45, -4.22, 152, .045), st('L', .74, 1.12, 5.40, -4.20, 152, .03),
      st('R', 1.42, 1.70, 5.95, -4.55, 150, .05), st('L', 1.62, 1.92, 6.45, -4.85, 150, .05), st('R', 1.86, 2.16, 6.75, -5.02, 152, .04)])
def sees(u):
    fr = sm((u - 1.05) / .25); p = SEE.pose(u, lean=kf(u, (.8, .03), (1.15, -.10), (1.5, -.13), (2.2, -.04)), shrug=kf(u, (1.05, 0.), (1.25, .045), (2.2, .035)), hpitch=-.22 + .06 * (1 - fr), hyaw=kf(u, (0, -8), (.5, 0)) * R)
    p['al'] = tuple(a * (1 - fr) + b * fr for a, b in zip(p['al'], (-.06, .24, .60))); p['ar'] = tuple(a * (1 - fr) + b * fr for a, b in zip(p['ar'], (.02, .26, .85))); p['eye'] = 1.5; p['brow'] = 1.; return p
def know(u):
    """close-up of the meeting: the breath stops, the eyes run over the other one, and he understands whose turn it is"""
    p = sees(1.0); a = sm((u - .04) / .10); q = sm((u - .74) / .24)
    p.update(yaw=196 * R, twist=0., al=(-.05, .2, .4), ar=(-.02, .2, .4), hyaw=kf(u, (0, 2), (.30, -2), (.55, 6), (.70, -3), (1.2, -5)) * R, hpitch=kf(u, (0, -.10), (.12, -.20), (.70, -.16), (.98, -.02), (1.2, -.03)), lean=-.06 * a, shrug=.034 * a - .030 * q + .003 * np.sin(u * 40) * (1 - q),
             eye=1.0 + .62 * a - .50 * q, brow=.25 + .85 * a - .85 * q, mouth=.48 * a * (1 - sm((u - .60) / .2)), pale=.5 * a, smile=0.)
    return p
# ---------------------------------------------------------------- pressed to the wall by the exit while the train comes in
def hidden(u, w):
    L, Q = stance(8.10, -4.92, 176, .10, .0); br = np.sin(u * 9.5)
    p = pose(x=8.10, y=-4.92, yaw=176 * R, lean=-.09, shrug=.03 + .006 * br, twist=-10 * R, hyaw=kf(u, (0, -58), (.35, -64), (.95, -64), (1.35, -20)) * R, hpitch=kf(u, (0, -.12), (.25, .10), (.5, -.05)), drop=.03 + kf(u, (.12, 0), (.32, .035), (.8, .01)), al=(-.20, .30, .25), ar=(-.24, .34, .28), hairw=w * .06, hem=(-w * .02, w * .07 * (1 + .3 * np.sin(u * 21))), eye=1.5, brow=1.)
    p['feet_world'] = ((L[0], L[1], 0, L[2] * R, 0), (Q[0], Q[1], 0, Q[2] * R, 0)); return p
# ---------------------------------------------------------------- slips in through the far door (times on part 1's clock)
IN = Walk(stance(5.02, -.60, 182), [st('L', 11.12, 11.46, 4.62, -.58, 176, .05), st('R', 11.42, 11.76, 4.22, -.40, 130, .05), st('L', 11.72, 12.06, 4.14, .10, 92, .085), st('R', 12.02, 12.36, 4.20, .72, 84, .085), st('L', 12.32, 12.66, 4.28, 1.20, 90, .06), st('R', 12.62, 12.96, 4.30, 1.46, 110, .05)])
def slip(t):
    c = 1 - sm((t - 11.1) / .4); p = IN.pose(t, lean=.07 - .10 * c, hpitch=-.18, hyaw=kf(t, (10.2, -4), (11.2, 0), (11.5, 22), (11.9, 34), (12.4, 10)) * R, shrug=.025 + .006 * np.sin(t * 9), drop=.03)
    p['al'] = tuple(a * (1 - c) + b * c for a, b in zip(p['al'], (-.12, .16, .3))); p['ar'] = tuple(a * (1 - c) + b * c for a, b in zip(p['ar'], (-.16, .26, .2))); return p
# ---------------------------------------------------------------- portrait: as frightened as the other one, he forces the smile (part 1 shows the other face meanwhile)
def mask(u):
    p = A1.double(17.0); br = np.sin(2 * np.pi * u / .62) * kf(u, (0, 1.), (1.2, .8), (1.55, .1), (2.0, .2)); tr = (np.sin(u * 47) * .5 + np.sin(u * 31)) * .03
    on = sm((u - 1.38) / .26); fear = 1 - on
    p.update(hpitch=kf(u, (0, .44), (.18, .42), (.62, -.10), (1.50, -.12), (1.62, -.16), (3, -.16)), brow=-.12 + 1.07 * fear, eye=kf(u, (0, .05), (.30, .05), (.46, 1.50), (1.38, 1.42), (1.62, 1.12), (3, 1.12)),
             smile=kf(u, (.62, 0.), (.95, .52), (1.05, .40), (1.32, .80), (1.62, .62), (3, .62)) + tr * kf(u, (.62, 0), (.8, 1), (1.4, 1), (1.5, 0)), pale=fear, mouth=.25 * (1 - sm((u - .55) / .2)),
             tear=kf(u, (.42, .0), (.62, .16), (1.25, .72), (1.55, 1.), (2.0, 2.05)), shrug=kf(u, (0, .040), (1.35, .032), (1.62, -.012)) + .010 * br, chest=.006 * br, roll=.012 * np.sin(u * 5.1) * fear, hroll=.03 * np.sin(u * 4.3) * fear); return p
# ---------------------------------------------------------------- the missing second and a half: one stumbles out, the other goes after him
def _wy():
    f = [A1.W1.foot(i, 20.56) for i in (0, 1)]
    return Walk(tuple((q[0], q[1], q[3] / R) for q in f), [('L', -.02, .30, .24, 1.06, 40, .06), ('R', .24, .56, .02, .52, 66, .08), ('L', .50, .84, .13, -.14, 96, .09), ('R', .78, 1.10, -.07, -.36, 86, .06), ('L', 1.06, 1.42, .13, -.50, 98, .05)])
WY = _wy()
def flee(u):
    p = WY.pose(u, lean=-.16 + .06 * sm((u - .9) / .4), hpitch=-.30, shrug=.045); f = 1.
    p['al'] = (.42 + .10 * np.sin(u * 13), .34, .75); p['ar'] = (.36 - .10 * np.sin(u * 13), .38, .85); p['eye'] = 1.6; p['brow'] = 1.; return p
WO = Walk(stance(4.30, 1.50, 180), [st('R', .04, .34, 3.72, 1.52, 180, .05, fwd=.08), st('L', .28, .58, 3.02, 1.50, 180, .05, fwd=.08), st('R', .52, .82, 2.32, 1.42, 184, .05, fwd=.08), st('L', .76, 1.06, 1.66, 1.20, 196, .05, fwd=.08), st('R', 1.00, 1.30, 1.08, .84, 214, .05, fwd=.06), st('L', 1.24, 1.54, .66, .56, 240, .04), st('R', 1.46, 1.72, .53, .455, 262, .03)])
def after(u):
    """even pace, level head, arms barely moving"""
    p = WO.pose(u, hpitch=-.22, lean=-.05); 
    for a in ('al', 'ar'): sw, ab, el = p[a]; p[a] = (sw * .35, .05, .06)
    p['smile'] = .62; p['brow'] = -.12; p['eye'] = 1.12; return p
# ---------------------------------------------------------------- the ride: the mask falls, relief, darkness, nothing left
OFF, ON = 1.92, 2.34
def ride(u):
    p = A1.double(24.); q = sm((u - .42) / .5); br = np.sin(2 * np.pi * (u - .9) / 1.25) * sm((u - .85) / .2) * (1 - sm((u - 1.8) / .1))
    if u < ON:
        p.update(lean=.19 * (1 - sm((u - .35) / .6)) - .02 * q, hyaw=-24 * R * (1 - sm((u - .30) / .55)) + 6 * R * q, smile=kf(u, (.38, 1.), (.62, .55), (.86, 0.)), brow=kf(u, (.40, -.12), (.80, .95), (1.35, .70), (1.75, .5)), eye=kf(u, (.4, 1.12), (.75, 1.40), (1.12, 1.3), (1.32, .05), (1.70, .05), (1.80, 1.2)),
                 pale=.6 * q, mouth=kf(u, (.80, 0.), (1.05, .42), (1.45, .22), (1.8, .10)), tear=kf(u, (.78, 0.), (1.0, .2), (1.7, .95)), hpitch=kf(u, (.4, -.22), (1.0, -.02), (1.30, -.26), (1.62, -.10), (1.85, .04)), shrug=kf(u, (.45, -.012), (.80, .034), (1.05, .038), (1.50, -.030)) + .010 * br, chest=.006 * br, drop=.004 + kf(u, (1.0, 0), (1.5, .02)))
    else: p.update(lean=.10, hyaw=-24 * R, hpitch=-.20, smile=0., brow=.12, eye=.92 * A1.blink(u, 2.74), mouth=0., pale=0., tear=0., shrug=0., drop=.0)
    return p
# ---------------------------------------------------------------- steps out, walks under the lamp, becomes the first frame of part 1
OW = Walk(stance(.10, 1.02, -92), [st('L', .42, .84, .10, .52, -92, .06, fwd=.04), st('R', .80, 1.24, .10, -.10, -92, .085, fwd=.04), st('L', 1.20, 1.62, .10, -.62, -94, .06, fwd=.04)])
def out(u): return OW.pose(u, hpitch=-.18, shrug=0.)
H = A1.HOME
FW = Walk(stance(.10, -.60, -94), [st('R', -.10, .30, .10, -1.10, -96, .05, fwd=.04), st('L', .26, .68, .10, -1.40, -120, .05, fwd=.02), st('R', .66, 1.02, .10, -1.40, -165, .045), st('L', 1.00, 1.34, H[0], H[1], -210, .04), st('R', 1.30, 1.60, H[0], H[1], -210, .035)])
def last(u, t1):
    """t1 = time on part 1's clock (negative until the very last frame)"""
    a = A1.man(max(t1, 0.) if t1 > -.02 else t1); a['hpitch'] -= .22
    if u > 1.62: return a
    p = FW.pose(u, hpitch=kf(u, (0, -.2), (1.2, a['hpitch'])), hyaw=kf(u, (.9, 0.), (1.6, a['hyaw']))); return p
def still(p):
    """what the puddle shows of him: the head stays down"""
    q = dict(p); q['hpitch'] = .42; q['hyaw'] = 0.; q['al'] = q['ar'] = (0, .02, .03); return q
