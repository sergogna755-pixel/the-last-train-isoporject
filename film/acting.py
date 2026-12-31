"""Performance: one continuous timeline for the man (seconds of film time) and one for the double.
Walking is driven by footsteps: a planted foot has a fixed world position, the body travels over it."""
import numpy as np
from .man import pose
R = np.pi / 180
def sm(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)
def kf(t, *ks):
    """keyframes (time, value) with ease in/out between holds"""
    if t <= ks[0][0]: return ks[0][1]
    for (a, va), (b, vb) in zip(ks, ks[1:]):
        if t < b:
            u = sm((t - a) / (b - a)); return tuple(p * (1 - u) + q * u for p, q in zip(va, vb)) if isinstance(va, tuple) else va * (1 - u) + vb * u
    return ks[-1][1]
def osc(t, t0, amp, hz, damp): return 0. if t < t0 else amp * np.exp(-damp * (t - t0)) * np.sin(2 * np.pi * hz * (t - t0))

class Walk:
    """steps: (foot, t0, t1, x, y, yaw_deg, lift). start: ((xL,yL,yawL),(xR,yR,yawR))"""
    def __init__(s, start, steps):
        s.tr = [[(-9., -9., start[0][0], start[0][1], start[0][2] * R, 0)], [(-9., -9., start[1][0], start[1][1], start[1][2] * R, 0)]]
        for f, a, b, x, y, yw, lift in steps: s.tr[0 if f == 'L' else 1].append((a, b, x, y, yw * R, lift))
    def foot(s, i, t, ease=True, spread=0.):
        tr = s.tr[i]; cur = tr[0]
        for nx in tr[1:]:
            a, b = nx[0] - spread * .3, nx[1] + spread
            if t < a: break
            if t < b:
                u = (t - a) / (b - a); e = sm(u) * .6 + u * .4 if ease else u
                x, y, w = [cur[k] * (1 - e) + nx[k] * e for k in (2, 3, 4)]; back = np.hypot(nx[2] - cur[2], nx[3] - cur[3]); d = np.array([nx[2] - cur[2], nx[3] - cur[3]]); fw = d @ np.array([np.cos(w), np.sin(w)])
                z = nx[5] * np.sin(np.pi * u) ** .85; k = np.clip(fw / .45, -1, 1)
                pit = k * (.62 * np.exp(-((u - .10) / .16) ** 2) - .30 * np.exp(-((u - .90) / .13) ** 2)) if k > 0 else -k * (.38 * np.exp(-((u - .92) / .12) ** 2))
                return x, y, z, w, pit, u
            cur = nx
        return cur[2], cur[3], 0., cur[4], 0., -1.
    def body(s, t):
        """travel point, heading, support shift"""
        a, b = s.foot(0, t, True, .10), s.foot(1, t, True, .10); x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2; yaw = (s.foot(0, t - .03, True, .14)[3] + s.foot(1, t - .03, True, .14)[3]) / 2
        return x, y, yaw
    def lift_bias(s, t):
        """-1 weight on right .. +1 on left; shifts just BEFORE the other foot leaves the ground"""
        v = 0.
        for i, sg in ((0, -1), (1, 1)):
            for nx in s.tr[i][1:]: v += sg * sm((t - nx[0] + .16) / .16) * (1 - sm((t - nx[1] + .02) / .20))
        return v
    def pose(s, t, **ov):
        x, y, yaw = s.body(t); fL, fR = s.foot(0, t), s.foot(1, t); d = np.array([np.cos(yaw), np.sin(yaw)]); l = np.array([-d[1], d[0]])
        x0, y0, _ = s.body(t - .05); x1, y1, _ = s.body(t + .05); x2, y2, _ = s.body(t - .20); v = np.array([x1 - x0, y1 - y0]) / .1; vp = np.array([x - x2, y - y2]) / .2; sp = v @ d
        lag = lambda q: ((np.array(s.foot(1, q)[:2]) - np.array(s.foot(0, q)[:2])) @ d)
        str_ = lag(t - .07); bias = s.lift_bias(t)
        side = l @ (np.array(fL[:2]) - np.array(fR[:2])); sway = bias * .022 + ov.pop('sway', 0.)
        bx, by = x + sway * l[0], y + sway * l[1]
        # hips drop just enough that both feet stay reachable (gives the natural bob)
        drop = .018
        for f, sg in ((fL, 1), (fR, -1)):
            hipxy = np.array([bx, by]) + l * sg * .095; an = np.array(f[:2]) - .02 * np.array([np.cos(f[3]), np.sin(f[3])]); hz = np.hypot(*(an - hipxy)); az = .085 + f[2] + max(0, f[4]) * .16
            drop = max(drop, .925 - .02 - az - np.sqrt(max(1e-4, .852 ** 2 - hz ** 2)))
        p = pose(x=x, y=y, yaw=yaw, sway=sway, drop=drop + ov.pop('drop', 0.), lean=.045 * sp + ((v - vp) @ d) * .05 + ov.pop('lean', 0.), roll=-bias * .035 + ov.pop('roll', 0.),
                 twist=-.22 * str_ + ov.pop('twist', 0.), al=(.10 + .62 * str_, .12, .20 + .25 * max(0, str_)), ar=(.10 - .62 * str_, .12, .20 + .25 * max(0, -str_)),
                 hem=(-.05 * sp - .12 * ((v - vp) @ d) + ov.pop('hemx', 0.), .02 * bias + ov.pop('hemy', 0.)))
        p['feet_world'] = ((fL[0], fL[1], fL[2], fL[3], fL[4]), (fR[0], fR[1], fR[2], fR[3], fR[4])); p.update(ov); return p

def stance(x, y, yaw, w=.105, fwd=.03):
    a = yaw * R; d = np.array([np.cos(a), np.sin(a)]); l = np.array([-d[1], d[0]]); p = np.array([x, y]); L = p + l * w + d * fwd; Rr = p - l * w - d * fwd; return (L[0], L[1], yaw + 9), (Rr[0], Rr[1], yaw - 9)
def st(foot, t0, t1, x, y, yaw, lift=.055, w=.105, fwd=0.):
    """step landing at a stance around body point x,y"""
    L, Q = stance(x, y, yaw, w, 0.); q = L if foot == 'L' else Q; a = yaw * R; return (foot, t0, t1, q[0] + np.cos(a) * fwd, q[1] + np.sin(a) * fwd, q[2], lift)

HOME = (.10, -1.38, 150)
CUT_OUT = 20.72
STEPS = [
 # turn toward the tunnel light
 st('R', 4.55, 4.95, .06, -1.40, 78, .05), st('L', 5.02, 5.40, .06, -1.40, 62, .05),
 # train rushes past: half a step back from the edge
 st('R', 5.86, 6.18, .02, -1.60, 70, .05), st('L', 6.26, 6.58, .02, -1.60, 74, .045),
 # square up to the doors
 st('L', 7.10, 7.48, .02, -1.60, 96, .045), st('R', 7.52, 7.86, .02, -1.60, 90, .04),
 # approach and board
 st('L', 10.10, 10.58, .02, -1.12, 90, .06), st('R', 10.56, 11.02, .02, -.62, 90, .06), st('L', 11.02, 11.50, .03, -.02, 90, .085), st('R', 11.48, 11.96, .06, .56, 86, .085),
 st('L', 11.94, 12.40, .10, 1.02, 80, .06), st('R', 12.40, 12.84, .14, 1.20, 64, .05),
 # turns into the carriage, two slow steps, stops
 st('L', 13.10, 13.56, .34, 1.36, 22, .055), st('R', 13.62, 14.12, .66, 1.40, 4, .055), st('L', 14.30, 14.78, .78, 1.42, 0, .035),
 # small step backward
 st('R', 19.92, 20.38, .42, 1.34, 2, .035),  st('L', 20.62, 20.98, .16, 1.10, 14, .035),
]
W1 = Walk(stance(*HOME), STEPS)
# after the cut outside: he backs out of the doorway and freezes on the platform
W2 = Walk(((.13, -.14, 96), (-.07, -.36, 86)), [('L', 20.50, 20.94, .13, -.56, 98, .06), ('R', 21.00, 21.44, -.09, -.75, 86, .045), ('L', 21.54, 21.88, .11, -.73, 98, .025)])

def wind(t):                                            # piston wind pushed out of the tunnel by the train
    g = np.exp(-((t - 5.75) / .55) ** 2) + .45 * np.exp(-((t - 6.6) / .7) ** 2) + .18 * np.exp(-((t - 4.9) / .4) ** 2); return g
def blink(t, *ts):
    for b in ts:
        if abs(t - b) < .07: return .05
    return 1.
def man(t, tiny=False):
    """pose of the protagonist at film time t"""
    br = np.sin(2 * np.pi * t / 3.1); fear = kf(t, (14.9, 0.), (16.6, .55), (17.6, .9), (19.6, 1.), (24, 1.))
    br = br * (1 - fear) + np.sin(2 * np.pi * t / 1.55) * fear * .8
    # gaze lands first, then the head, then the shoulders
    hy = kf(t, (.55, 10), (1.00, -88), (1.95, -86), (2.35, 6), (3.45, 8), (3.90, -86), (4.55, -88), (5.05, -40), (5.85, -52), (6.30, 0), (6.75, 46), (7.15, 30), (7.60, -4), (9.05, -2), (9.38, -30), (9.72, -28), (10.02, 14), (10.40, 0),
            (11.95, 0), (12.28, 46), (12.86, 44), (13.20, -18), (13.75, -6), (14.55, 0), (24, 0)) * R
    tw = kf(t, (.72, 4), (1.25, -26), (1.95, -26), (2.45, 4), (3.6, 4), (4.10, -30), (4.55, -30), (5.10, 0), (6.35, 0), (6.9, 14), (7.4, 0), (9.2, 0), (9.6, -8), (9.9, -6), (10.2, 0), (12.05, 0), (12.45, 16), (12.95, 14), (13.4, 0), (24, 0)) * R
    hp = kf(t, (0, .02), (.3, .02), (1.0, -.04), (1.95, -.02), (2.42, .50), (3.40, .52), (3.78, -.02), (5.0, -.05), (9.0, 0.), (9.45, .16), (9.8, .12), (10.05, .10), (10.5, .12), (11.6, .16), (12.2, .02), (14.7, .02), (15.05, -.12), (16.6, -.14), (20, -.10), (24, -.12))
    sway = kf(t, (.12, -.034), (.70, .036), (1.9, .036), (2.6, .012), (4.4, .010), (4.9, 0), (7.9, 0.), (8.3, .022), (9.1, .022), (9.95, -.012), (10.1, 0), (14.9, 0), (24, 0)) * (1 if t < 14.9 else 0)
    roll = -sway * 1.1
    lean = kf(t, (0, .0), (2.0, .0), (2.5, .05), (3.4, .05), (3.8, -.01), (5.5, 0.), (5.95, -.10), (6.6, -.05), (7.2, 0), (9.15, 0), (9.55, .13), (9.95, .10), (10.12, -.045), (10.42, .03), (11, 0), (14.75, 0), (15.3, -.045), (19.9, -.07), (20.4, -.10), (21, -.07), (24, -.06))
    shrug = kf(t, (5.4, 0.), (5.9, .018), (7.0, .0), (9.95, 0.), (10.10, .012), (10.5, 0), (14.95, 0), (15.40, .030), (19.9, .034), (20.3, .046), (24, .042)) + br * .004
    w = wind(t); fl = np.sin(t * 19) * .5 + np.sin(t * 31 + 1) * .3
    hemx = -w * (.06 + .035 * fl); hemy = w * (.05 * fl)
    kw = dict(hyaw=hy, twist=tw, hpitch=hp, sway=sway, roll=roll, lean=lean, shrug=shrug, chest=br * .004, hemx=hemx, hemy=hemy, hairw=w * (.07 + .07 * fl), drop=kf(t, (5.6, 0), (6.0, .02), (6.8, 0), (9.92, 0), (10.10, .018), (10.4, 0), (15.0, 0), (15.5, .012), (24, .016)))
    if t < CUT_OUT: p = W1.pose(t, **kw)
    else:
        kw.update(hyaw=0., hpitch=-.06, twist=0.); p = W2.pose(t, **kw)
    # wristwatch: left forearm comes up across the chest, elbow leads, wrist arrives, small settle; drops with overlap
    up = kf(t, (1.98, 0.), (2.52, 1.), (3.52, 1.), (3.98, 0.)); dip = osc(t, 2.50, .03, 2.2, 5.)
    if up > .002:
        rest = np.array([.05, .235, -.42]); mid = np.array([.27, .16, -.22]); hi = np.array([.255, .035, -.045 + dip]); u = up; h = (1 - u) ** 2 * rest + 2 * u * (1 - u) * mid + u * u * hi; p['hl'] = tuple(h)
    # fear pulls the forearms in and stiffens the arms
    if fear > 0 and t < 24:
        f = sm(kf(t, (15.0, 0.), (15.7, .5), (19.9, .55), (20.3, 1.), (24, 1.))); la, ra = p['al'], p['ar']
        p['al'] = tuple(a * (1 - f) + b * f for a, b in zip(la, (-.04, .16, .62))); p['ar'] = tuple(a * (1 - f) + b * f for a, b in zip(ra, (.0, .19, .42)))
    p['eye'] = kf(t, (14.8, 1.), (15.05, 1.35), (16.6, 1.15), (16.95, 1.62), (24, 1.62)) * blink(t, .42, 2.9, 7.3, 9.9, 13.3)
    p['brow'] = kf(t, (14.8, .05), (15.2, .5), (16.75, .35), (17.05, 1.), (24, 1.)); p['mouth'] = kf(t, (16.8, .0), (17.12, .55), (17.6, .42), (24, .45)); p['pale'] = kf(t, (16.6, 0.), (17.0, 1.), (24, 1.)); return p
CUT_OUT = 20.72
def double(t):
    """Almost nothing moves. No breathing, no blinking, no sway: only the head, then the mouth."""
    up = kf(t, (17.95, .62), (18.75, -.16), (24, -.16)); smile = kf(t, (18.98, 0.), (19.62, .62), (22.42, .62), (22.86, 1.), (24, 1.))
    a = np.pi if t < CUT_OUT else -98 * R
    x, y = (4.30, 1.50) if t < CUT_OUT else (.53, .455)
    return pose(x=x, y=y, yaw=a, lean=0. if t < CUT_OUT else .19, hyaw=0. if t < CUT_OUT else -24 * R, hpitch=up if t < CUT_OUT else up - .06, smile=smile, drop=.004, fl=(0, .072, 0, 0, 0), fr=(0, -.072, 0, 0, 0), al=(.0, .02, .03), ar=(.0, .02, .03), shrug=-.012, eye=1.12, brow=-.12)
def reflection(t):
    """what the puddle shows of him: a man who does not move"""
    if t > 4.5: return None
    p = pose(x=HOME[0], y=HOME[1], yaw=HOME[2] * R, hpitch=.42, al=(0, .02, .03), ar=(0, .02, .03)); L, Q = stance(*HOME); p['feet_world'] = ((L[0], L[1], 0, L[2] * R, 0), (Q[0], Q[1], 0, Q[2] * R, 0)); return p
