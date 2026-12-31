"""Soundtrack of part 2, synthesised like part 1. Every event time is read from the film modules, so sound and picture cannot drift."""
import numpy as np, re, subprocess
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile
from film import shots as P1, acting as A1
from film2 import shots as S, acting as A
SR = 48000; DUR = S.N / S.FPS; n = int(SR * DUR); T = np.arange(n) / SR; rng = np.random.default_rng(23); at = S.at; LEN = {s[0]: round(s[1] * 30) / 30 for s in S.SHOTS}
def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, hi], 'band', fs=SR, output='sos'), x)
def lp(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x)
def hp(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x)
def noise(m=n): return rng.standard_normal(m)
def curve(*k): a = np.array(k, float); return np.interp(T, a[:, 0], a[:, 1])
def seg(nm, *k): return [(at(nm, u), v) for u, v in k]
def norm(x): return x / (np.abs(x).max() + 1e-9)
def db(x): return 10 ** (x / 20)
bus = {k: np.zeros((n, 2)) for k in ('amb', 'train', 'fx', 'mus')}; send = np.zeros((n, 2))
def put(b, x, t, g=0., pan=0., wet=.25):
    i = int(t * SR)
    if i < 0: x = x[-i:]; i = 0
    m = min(len(x), n - i)
    if m <= 0: return
    s = x[:m, None] * db(g) * np.array([np.sqrt((1 - pan) / 2), np.sqrt((1 + pan) / 2)]) * 1.414; bus[b][i:i + m] += s; send[i:i + m] += s * wet
def env(m, a, d): t = np.arange(m) / SR; return np.minimum(1, t / a) * np.exp(-t / d)
def full(x, b, g, pan=0., wet=.12): put(b, x, 0, g, pan, wet)
def span(*names):
    """1 while one of the shots is on screen, 25 ms edges"""
    c = np.zeros(n)
    for nm in names: a, b = at(nm, 0), at(nm, LEN[nm]); c = np.maximum(c, np.clip((T - a) / .025 + .5, 0, 1) * np.clip((b - T) / .025 + .5, 0, 1))
    return c
def tick(f=3200, d=.004): m = int(.03 * SR); return norm(bp(noise(m), f * .7, min(f * 1.5, 20000)) * env(m, .0003, d))
def thud(f, d, br=.5): m = int(.5 * SR); t = np.arange(m) / SR; return norm(np.sin(2 * np.pi * (f * t - f * .25 * t * t)) * np.exp(-t / d) + br * norm(bp(noise(m), 200, 900)) * np.exp(-t / (d * .4)) + .3 * br * norm(bp(noise(m), 1500, 5000)) * np.exp(-t / .006))
def hiss(d, lo=1500, hi=9000): m = int(d * SR); return norm(bp(noise(m), lo, hi)) * env(m, .02, d * .35)
def breath(d, up): m = int(d * SR); u = np.linspace(0, 1, m); return norm(bp(noise(m), 500 if up else 380, 2600 if up else 1700)) * np.sin(np.pi * u) ** 1.3
def wt(k): m = int(.05 * SR); t = np.arange(m) / SR; return (np.sin(2 * np.pi * (4100 if k % 2 else 3500) * t) * np.exp(-t / .004) + .5 * np.sin(2 * np.pi * 1450 * t) * np.exp(-t / .007))
def swell(d): m = int(d * SR); u = np.linspace(0, 1, m); return norm(bp(noise(m), 200, 1100) * .6 + np.sin(2 * np.pi * 92 * np.arange(m) / SR)) * u ** 3
def heart(g, t): put('mus', thud(74, .06, 1.1), t, g, 0, .1); put('mus', thud(82, .045, 1.0), t + .17, g - 4, 0, .1)
inside = span('other_a', 'face_y', 'mask', 'other_b', 'chase', 'glass', 'ride'); outside = 1 - inside; hush = curve((0, .10), (.25, .5), (at('alone', 0), 1), *seg('sees', (1.0, 1), (1.12, .35), (2.1, .7)), *seg('other_a', (0, .8)), *seg('face_y', (0, .5)), *seg('mask', (0, .30), (1.3, .20), (1.4, .10), (2.3, .16)), *seg('other_b', (1.05, .35)), *seg('chase', (.05, .9)), *seg('ride', (0, .8)), *seg('last', (0, 1), (1.6, 1), (1.76, .35), (2.5, .22)))
# ---------------------------------------------------------------- places
air = lp(noise(), 420) * .8 + bp(noise(), 420, 1500) * .5; air = norm(air) * (1 + .25 * np.sin(2 * np.pi * .13 * T)); stair = span('stairs')
full(air * outside * hush, 'amb', -31); full(norm(bp(noise(), 90, 260)) * outside * hush, 'amb', -31); full(norm(bp(noise(), 300, 900)) * stair, 'amb', -31, 0, .5)
room = sum(a * np.sin(2 * np.pi * f * T + p) for f, a, p in ((146, .5, 0), (147.3, .5, 1), (219, .25, 2), (331, .12, .5))); full(room * outside * hush, 'amb', -37); full(norm(hp(noise(), 7500)) * (.4 + .6 * outside) * hush, 'amb', -42)
la = np.ones(n) * .85
def lampcurve(nm, fn):
    a, b = int(at(nm, 0) * SR), int(at(nm, LEN[nm]) * SR); g = np.arange(a, min(b, n), 48); la[a:b] = np.interp(np.arange(a, min(b, n)), g, [fn(i / SR - at(nm, 0)) for i in g])
lampcurve('alone', lambda u: .3 if 1.52 < u < 1.58 or 1.66 < u < 1.71 else 1.); lampcurve('sees', lambda u: P1.lampA(2.1 + u)); lampcurve('last', lambda u: 1. if u < 1.62 else (.15 if u < 1.70 else (.9 if u < 1.76 else P1.lampA(u - S.LAST))))
hum = sum(a * np.sin(2 * np.pi * f * T) for f, a in ((100, .6), (200, .5), (300, .35), (500, .3), (700, .22), (1100, .12), (1700, .08))); fizz = norm(bp(noise(), 2200, 5200) * (.5 + .5 * np.sign(np.sin(2 * np.pi * 100 * T))))
full((hum * .5 + fizz * .35) * la ** 1.5 * outside * (1 - stair) * hush, 'amb', -33, .15); inh = norm(sum(a * np.sin(2 * np.pi * f * T) for f, a in ((200, .4), (400, .4), (600, .3), (1000, .22), (1400, .1))))
cab = np.ones(n); cab[(T > at('glass', .60)) & (T < at('glass', .66)) | (T > at('glass', .74)) & (T < at('glass', .84)) | (T > at('ride', A.OFF)) & (T < at('ride', A.ON))] = 0; full((inh + .3 * fizz) * cab * inside * np.maximum(hush, .3), 'amb', -32, .1, .1)
for nm, us in (('alone', (1.52, 1.58, 1.66)), ('glass', (.60, .66, .74, .84)), ('ride', (1.74, 1.79, 1.85, 1.92, 2.34, 2.38)), ('last', (1.62, 1.70, 1.76, 2.02, 2.12))):
    for u in us: put('fx', tick(2500, .01), at(nm, u), -18, -.1, .4)
# ---------------------------------------------------------------- station clock: it strains, clicks, falls back. Close in the insert, far on the "other" platform
def strain():
    m = int(.42 * SR); t = np.arange(m) / SR; x = norm(bp(noise(m), 900, 2600)) * env(m, .0004, .006) + .8 * np.sin(2 * np.pi * 310 * t) * np.exp(-t / .022); q = int(.12 * SR); b = np.zeros(m); b[q:] = (.55 * np.sin(2 * np.pi * 205 * t[:-q]) * np.exp(-t[:-q] / .03) + .4 * norm(bp(noise(m - q), 500, 1500)) * np.exp(-t[:-q] / .008))
    return norm(x + b + .10 * np.sign(np.sin(2 * np.pi * 50 * t)) * np.exp(-((t - .07) / .05) ** 2))
for k in range(3): put('fx', strain(), at('clock', k * .5), -8, .05, .7)
for u in (.55, 1.05): put('fx', strain(), at('emerge', u), -20, -.4, 1.)
for u in (.1, .6, 1.1, 1.6, 2.1): put('fx', strain(), at('sees', u), -25, .3, 1.)
for u in (1.35, 1.85): put('fx', strain(), at('last', u), -24, .4, 1.)
for k, u in enumerate((.02, .22)): put('fx', wt(k), at('depart', u), -22, -.1, .25)                      # the wristwatch that ended part 1
for k, u in enumerate((2.42, 2.62, 2.82)): put('fx', wt(k), at('ride', u), -25 + k, 0, .1)               # it is ticking again once he has forgotten
for k, u in enumerate((1.86, 2.06, 2.26, 2.44)): put('fx', wt(k), at('last', u), -21, -.1, .3)
# ---------------------------------------------------------------- train
body = norm(lp(noise(), 130)); voice = norm(np.tanh(3 * norm(bp(noise(), 160, 520)))); grit = norm(bp(noise(), 700, 2600))
drive = curve((0, 0), *seg('depart', (.22, 0), (.6, .18), (1.2, .55), (1.95, .95)), *seg('alone', (0, 1.), (.5, .75), (.9, .30), (1.5, .08), (1.75, .03)), *seg('clock', (.3, 0)), *seg('hide', (0, .7), (.18, 1.15), (.9, .95), (1.55, .72)), *seg('slip', (.02, .0)), *seg('glass', (.86, 0), (1.45, .32)), *seg('ride', (0, .62), (1.9, .70), (2.3, .75), (2.95, .60)), *seg('out', (.02, 0)), *seg('last', (0, .85), (.5, .60), (.95, .22), (1.6, .04), (1.9, 0)), (DUR, 0))
gm = 1 + .30 * np.sin(2 * np.pi * np.cumsum(4 + 5 * drive) / SR); mf = .85 + .15 * outside; full(body * drive * gm * mf, 'train', -7, -.1, .3); full(voice * drive * gm * mf, 'train', -11, 0, .35); full(grit * drive ** 1.3 * (.35 + .65 * outside), 'train', -17, .1, .35)
motor = 2 * np.pi * np.cumsum(70 + 150 * np.interp(T, *zip(*[(0, 0), *seg('depart', (.22, 0), (2., 1.)), *seg('alone', (0, 1), (1.2, 1.5)), *seg('glass', (.86, 0), (1.45, .5)), *seg('ride', (0, 1.2), (3, 1.3)), *seg('last', (0, 1.), (1.4, 1.6))]))) / SR
full(norm(np.sin(motor) + .5 * np.sin(2 * motor + 1) + .35 * np.sin(5 * motor)) * drive, 'train', -23, -.1, .3)
def clack(): m = int(.18 * SR); t = np.arange(m) / SR; return norm(np.sin(2 * np.pi * 92 * t) * np.exp(-t / .05) + .8 * np.sin(2 * np.pi * 410 * t) * np.exp(-t / .02) + .5 * bp(noise(m), 1200, 3800) * np.exp(-t / .008))
for nm, us, g in (('depart', (1.0, 1.42, 1.72, 1.95), -20), ('alone', (.18, .24, .52, .58, .86, .92), -18), ('hide', (.12, .18, .42, .48, .72, .78, 1.04, 1.11, 1.38, 1.46), -14), ('ride', (.10, .17, .62, .69, 1.14, 1.21, 1.66, 1.73, 2.18, 2.25, 2.70, 2.77), -17), ('last', (.10, .16, .42, .48, .74, .80), -20)):
    for j, u in enumerate(us): put('train', clack(), at(nm, u), g - (j % 2) * 3 - (u * 5 if nm in ('alone', 'last') else 0), .1 if nm == 'hide' else -.2, .5)
for nm, u, g in (('depart', .22, -13), ('depart', .34, -19), ('glass', .86, -14), ('glass', .97, -20)): put('train', thud(74 if g > -15 else 130, .10, .8), at(nm, u), g, -.1, .4)
idle = norm(norm(sum(a * np.sin(2 * np.pi * f * T + p) for f, a, p in ((118, .5, 0), (236, .4, 1), (237.5, .3, 2), (354, .22, 0), (590, .1, 1)))) + .4 * norm(bp(noise(), 200, 900))); full(idle * np.maximum(span('depart', 'slip', 'out') * .7, span('other_a', 'face_y', 'mask', 'other_b', 'chase', 'glass')) * np.maximum(hush, .12), 'train', -26, 0, .1)
W = curve((0, 0), *seg('depart', (.8, 0), (1.9, .6)), *seg('alone', (.5, 1.), (1.2, .2), (1.7, 0)), *seg('hide', (0, .5), (.4, 1), (1.55, .6)), *seg('slip', (.05, 0)), *seg('last', (0, .5), (.5, .8), (1.1, .1), (1.4, 0)), (DUR, 0)); full(norm(bp(noise(), 350, 1400)) * W, 'train', -17, 0, .3)
sq = curve((0, 0), *seg('hide', (0, 0), (.8, .2), (1.5, .9), (1.6, 0)), (DUR, 0)); ph = 2 * np.pi * T; full((np.sin(1960 * ph) + .6 * np.sin(2630 * ph + 1) + .35 * np.sin(3290 * ph)) * sq * (.7 + .3 * norm(lp(noise(), 30))), 'train', -32, -.2, .6)
# ---------------------------------------------------------------- doors
def slide(t0, t1, g): m = int((t1 - t0) * SR); u = np.linspace(0, 1, m); e = np.sin(np.pi * np.clip(u * 1.02, 0, 1)) ** .5; put('fx', norm((norm(bp(noise(m), 180, 700)) + .4 * norm(bp(noise(m), 1800, 5200))) * e * (1 + .3 * np.sin(2 * np.pi * 23 * u * (t1 - t0)))), t0, g, -.15, .3)
put('fx', hiss(.45, 2200, 9000), at('chase', 1.05), -23, -.15, .3); slide(at('chase', 1.08), at('glass', .47), -19); put('fx', thud(96, .10, .9), at('glass', .47), -9, -.1, .45); put('fx', thud(260, .025, 1.), at('glass', .54), -17, -.1, .3)
put('fx', hiss(.6), at('out', -.02), -20, -.1, .5); slide(at('out', .0), at('out', .58), -19); put('fx', thud(120, .06, .8), at('out', .57), -12, -.15, .35)
# ---------------------------------------------------------------- footsteps
def step(metal, soft):
    m = int(.30 * SR); t = np.arange(m) / SR; f = 165 if metal else 120; x = np.sin(2 * np.pi * f * t) * np.exp(-t / (.05 if metal else .025)) + .9 * norm(bp(noise(m), 300, 1300)) * np.exp(-t / .018) + .5 * norm(bp(noise(m), 2500, 13000)) * np.exp(-t / .008)
    if metal: x += .35 * np.sin(2 * np.pi * 437 * t) * np.exp(-t / .06)
    s = np.zeros(m); q = int(.055 * SR); s[q:] = x[:-q] * .5; return norm(x + s) * (.55 if soft else 1)
def walk(W, nm, g, pan=0., wet=.4, metal=None, t0=0., soft=False):
    for tr in W.tr:
        for s in tr[1:]:
            u = s[1] - t0
            if 0 <= u < LEN[nm]: put('fx', step(s[3] > -.05 if metal is None else metal, soft), at(nm, u - .02), g, pan, wet)
walk(A.SW, 'stairs', -10, 0, .9, False); walk(A.EW, 'emerge', -14, .3, .6, False); walk(A.SEE, 'sees', -17, .5, .5, False); walk(A.IN, 'slip', -18, .4, .3, None, 10.55, True)
walk(A.WY, 'chase', -13, -.1, .25); walk(A.WO, 'chase', -15, .3, .25, True); walk(A.OW, 'out', -14, -.1, .4); walk(A.FW, 'last', -18, -.2, .5, False)
for (f, a, b, x, y, yw, l) in A1.STEPS:
    if 10.55 < b < 12.5: put('fx', step(y > -.05, l < .05), at('slip', b - 10.58), -17, -.4, .3)
    if 14.35 < b < 15.8: put('fx', step(True, l < .05), at('other_a', b - 14.38), -17, .4, .25)
def cloth(d): m = int(d * SR); return norm(bp(noise(m), 900, 4200)) * np.hanning(m)
for nm, u, d, g in (('depart', 1.0, .6, -33), ('alone', 1.1, .5, -31), ('sees', .45, .4, -34), ('sees', 1.05, .3, -25), ('hide', .1, .3, -28), ('mask', .2, .4, -30), ('ride', .5, .5, -30)): put('fx', cloth(d), at(nm, u), g, 0, .1)
for nm, u, d, up, g in (('alone', .95, .5, 1, -25), ('alone', 1.45, .35, 0, -25), ('stairs', .15, .26, 1, -20), ('stairs', .45, .26, 0, -20), ('stairs', .75, .26, 1, -19), ('stairs', 1.05, .26, 0, -19), ('stairs', 1.35, .26, 1, -18), ('stairs', 1.65, .26, 0, -18), ('emerge', .1, .28, 1, -20), ('emerge', .45, .3, 0, -21), ('emerge', .85, .42, 1, -18),
      ('sees', 1.03, .30, 1, -15), ('hide', .15, .3, 1, -24), ('hide', 1.0, .35, 0, -25), ('slip', .2, .4, 0, -27), ('face_y', .10, .45, 1, -20), ('mask', .30, .26, 1, -18), ('mask', .60, .26, 0, -20), ('mask', .90, .24, 1, -18), ('mask', 1.16, .22, 0, -20), ('chase', .05, .3, 1, -18), ('chase', .5, .3, 0, -21), ('chase', .9, .3, 1, -20), ('ride', .78, .48, 1, -16), ('ride', 1.30, .60, 0, -13)): put('fx', breath(d, up), at(nm, u), g, .05, .2)
# ---------------------------------------------------------------- tension; the glass motif is the smile's sound from part 1
ten = curve((0, .28), (.4, .1), *seg('alone', (0, 0)), *seg('stairs', (0, .05), (1.95, .55)), *seg('emerge', (.05, .1), (.9, .25)), *seg('sees', (0, .3), (.95, .5), (1.06, 1.), (2.1, .55)), *seg('hide', (.5, .5)), *seg('slip', (0, .45), (1.9, .8)), *seg('other_a', (.2, .65), (1.4, .9)), *seg('face_y', (.1, 1.), (.65, 1.)), *seg('mask', (.1, .75), (1.30, 1.05), (1.42, .10), (2.25, .15)), *seg('other_b', (.2, .5), (1.05, 1.)), *seg('chase', (.1, 1.), (1.4, .8)), *seg('glass', (.4, .8), (.6, .3), (1.4, .3)), *seg('ride', (.3, .35), (.8, 0), (1.9, 0), (2.0, .25), (2.36, .55), (2.9, .4)), *seg('out', (.2, .15)), *seg('last', (.5, .10), (1.6, .15), (1.8, .32), (2.45, .1)))
dr = sum(a * np.sin(2 * np.pi * f * T + .7 * np.sin(2 * np.pi * r * T)) for f, a, r in ((55, .5, .1), (58.3, .42, .13), (110.6, .5, .09), (116.5, .45, .07), (233, .42, .11), (329.6, .34, .08), (349.2, .32, .06), (466, .16, .12), (698, .10, .15))); dr = np.tanh(1.4 * dr / 2.2)
edge = norm(hp(np.tanh(4 * dr), 260, 4)); full(dr * ten, 'mus', -21, 0, .3); full(edge * ten, 'mus', -23, .1, .4); bow = norm(bp(noise(), 640, 760, 1) * (.6 + .4 * np.sin(2 * np.pi * .7 * T)) + .5 * bp(noise(), 1700, 2500)); full(bow * ten ** 1.5, 'mus', -27, -.2, .7)
gl = sum(a * np.sin(2 * np.pi * f * T + 2 * np.sin(2 * np.pi * r * T)) for f, a, r in ((932.3, .5, .21), (987.8, .5, .17), (1479.9, .25, .13), (1568, .22, .19)))
full(gl * curve((0, .55), (.5, .3), (1.6, 0), *seg('sees', (1.0, 0), (1.10, .8), (2.1, .1)), *seg('hide', (.4, 0)), *seg('face_y', (0, 0), (.4, .3)), *seg('mask', (.6, .1), (1.34, .15), (1.46, 1.0), (2.2, .7)), *seg('other_b', (1.0, 1.1)), *seg('chase', (.3, .4), (1.4, .2)), *seg('glass', (.47, .8), (.62, .2), (1.4, .1)), *seg('ride', (.5, 0), (1.92, 0), (2.32, .55), (2.9, .30)), *seg('out', (.3, .0)), *seg('last', (1.6, 0), (1.85, .30), (2.45, .10)), (DUR, 0)), 'mus', -28, .05, .8)
for nm, u, d, g in (('emerge', 0., 1.1, -20), ('sees', 1.06, .7, -19), ('chase', 0., .8, -18), ('ride', 2.34, .42, -19)): put('mus', swell(d), at(nm, u) - d, g, 0, .5)
for nm, u, f, g in (('sees', 1.06, 70, -11), ('chase', 0., 74, -11), ('ride', 2.34, 66, -14)): put('mus', thud(f, .23, 1.1), at(nm, u), g, 0, .7)
for nm, us, g in (('hide', (.2, .75, 1.3), -20), ('slip', (.3, .95, 1.6), -18), ('other_a', (.25, .85, 1.4), -16), ('face_y', (.42,), -14), ('mask', (.10, .52, .94), -12)):
    for u in us: heart(g, at(nm, u))
# ---------------------------------------------------------------- space + master
def ir(d, lo, hi): m = int(d * SR); t = np.arange(m) / SR; return np.stack([bp(noise(m), lo, hi) * np.exp(-t / (d * .22)) * np.minimum(1, t / .012) for _ in range(2)], 1)
I = ir(2.6, 180, 4200); I /= np.sqrt((I ** 2).sum(0)); wet = np.stack([fftconvolve(send[:, c], I[:, c])[:n] for c in range(2)], 1); wetg = (.55 * outside + .16 * inside)[:, None] * np.maximum(hush, .5)[:, None]
ride_ = curve((0, 0), *seg('alone', (.5, 0), (1.2, -9), (1.75, -11)), *seg('clock', (0, 1)), *seg('stairs', (0, 1), (1.9, 1)), *seg('emerge', (.1, -3), (1.5, -3)), *seg('sees', (.9, -3), (1.04, -9), (1.06, 0), (1.35, 0), (1.9, -7), (2.15, -7)), *seg('hide', (.05, -3.5), (1.55, -3.5)), *seg('slip', (.05, 4)), *seg('other_a', (.1, 5.5)), *seg('mask', (0, 4.5), (1.36, 4.5), (1.42, -3), (2.25, 0)), *seg('other_b', (0, 4.5), (1.0, 4)), *seg('chase', (.1, 3.), (1.4, 3.)), *seg('glass', (.4, 1.5), (.6, 3.5)), *seg('ride', (.05, -2), (1.9, -2), (1.96, -8), (2.25, -6), (2.34, 0), (2.5, -5), (2.95, -6)), *seg('out', (.05, -3)), *seg('last', (.1, -2), (1.0, -4), (1.6, -7), (1.62, -4), (1.8, -10), (2.4, -9)), (DUR, -9))      # fader: the carriage scenes must survive a phone speaker
mix = sum(bus.values()) + wet * wetg; mix *= db(ride_)[:, None]; mix = np.stack([hp(mix[:, c], 60) + .75 * bp(mix[:, c], 1500, 4500) + 1.6 * hp(mix[:, c], 6500) for c in range(2)], 1); mix *= curve((0, 0), (.02, 1), (DUR - .10, 1), (DUR - .01, .0), (DUR, 0))[:, None]
def limiter(x, th):
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    p = np.abs(x).max(1); w = int(.004 * SR); g = np.minimum(1, th / (maximum_filter1d(p, 2 * w + 1) + 1e-9)); return x * uniform_filter1d(g, w)[:, None]
def lufs(x):
    wavfile.write('out/_t2.wav', SR, (np.clip(x, -1, 1) * 32767).astype(np.int16)); o = subprocess.run('ffmpeg -hide_banner -nostats -i out/_t2.wav -af ebur128=peak=true -f null -'.split(), capture_output=True, text=True).stderr; q = o[o.rindex('Summary'):]
    return [float(re.search(k + r':\s+(-?[\d.]+)', q)[1]) for k in ('I', 'LRA', 'Peak')]
x = mix / np.abs(mix).max() * .5
for _ in range(4): L, R, P = lufs(x); x = limiter(x * db(-14.5 - L), db(-1.8))
print('LUFS %.1f  LRA %.1f  TP %.1f' % tuple(lufs(x))); wavfile.write('out/soundtrack2.wav', SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))
db_ = lambda s: 20 * np.log10(np.sqrt((s ** 2).mean()) + 1e-9)
ph_ = np.stack([hp(x[:, c], 280, 4) for c in range(2)], 1)
for nm in S.F0: q = [db_(ph_[int((at(nm, 0) + k * .25) * SR):int((at(nm, 0) + k * .25 + .25) * SR)]) for k in range(int(LEN[nm] / .25))]; print(f'{nm:8s} {at(nm, 0):5.1f}s  through a phone, every 0.25 s:', ' '.join(f'{v:4.0f}' for v in q))
