"""Soundtrack, synthesised. Every event time is read from the film modules (steps, doors, train, lamps), so sound and picture cannot drift."""
import numpy as np, sys
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile
from film import shots, acting, train
SR = 48000; DUR = shots.N / shots.FPS; n = int(SR * DUR); T = np.arange(n) / SR; rng = np.random.default_rng(11); F = shots.film
def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, hi], 'band', fs=SR, output='sos'), x)
def lp(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x)
def hp(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x)
def noise(m=n): return rng.standard_normal(m)
def curve(*k): a = np.array(k, float); return np.interp(T, a[:, 0], a[:, 1])
def db(x): return 10 ** (x / 20)
def norm(x): return x / (np.abs(x).max() + 1e-9)
bus = {k: np.zeros((n, 2)) for k in ('amb', 'train', 'fx', 'mus')}; send = np.zeros((n, 2))
def put(b, x, t, g=0., pan=0., wet=.25):
    i = int(t * SR); 
    if i < 0: x = x[-i:]; i = 0
    m = min(len(x), n - i)
    if m <= 0: return
    s = x[:m, None] * db(g) * np.array([np.sqrt((1 - pan) / 2), np.sqrt((1 + pan) / 2)]) * 1.414; bus[b][i:i + m] += s; send[i:i + m] += s * wet
def env(m, a, d): t = np.arange(m) / SR; return np.minimum(1, t / a) * np.exp(-t / d)
def full(x, b, g, pan=0., wet=.12): put(b, x, 0, g, pan, wet)
# ---------------------------------------------------------------- places
C = {s[0]: s[1] / 30 for s in shots.SHOTS}; in0, in1 = C['inside'], C['back']
outside = curve((0, 1), (in0 - .02, 1), (in0 + .05, .28), (in1 - .02, .28), (in1 + .04, 1), (24, 1)); inside = 1 - (outside - .28) / .72
hush = curve((0, 1), (F(17.9), 1), (F(18.3), .34), (F(20.7), .42), (F(20.8), .8), (F(22.9), .55), (F(23.2), .16), (24, .06))      # the world goes quiet when he raises his head
air = lp(noise(), 420) * .8 + bp(noise(), 420, 1500) * .5; air = norm(air) * (1 + .25 * np.sin(2 * np.pi * .11 * T))
full(air * outside * hush, 'amb', -31); full(norm(bp(noise(), 90, 260)) * outside * hush, 'amb', -31)
room = sum(a * np.sin(2 * np.pi * f * T + p) for f, a, p in ((146, .5, 0), (147.3, .5, 1), (219, .25, 2), (331, .12, .5))) ; full(room * outside * hush, 'amb', -38); full(norm(hp(noise(), 7500)) * (.4 + .6 * outside) * hush, 'amb', -41)
lampv = np.array([shots.lampA(t) for t in np.arange(0, 25, .005)]); la = np.interp(T, [F(t) for t in np.arange(0, 24.5, .005)], lampv[:4900])
hum = sum(a * np.sin(2 * np.pi * f * T) for f, a in ((100, .6), (200, .5), (300, .35), (500, .3), (700, .22), (1100, .12), (1700, .08))); fizz = bp(noise(), 2200, 5200) * (.5 + .5 * np.sign(np.sin(2 * np.pi * 100 * T)))
full((hum * .5 + norm(fizz) * .35) * la ** 1.5 * outside * hush, 'amb', -33, .15)
def tick(f=3200, d=.004): m = int(.03 * SR); return norm(bp(noise(m), f * .7, min(f * 1.5, 20000)) * env(m, .0003, d))
for t in (.10, .17, .27): put('fx', tick(2600, .008) + .0, t, -17, .2, .5)                                   # starter clicks as the tube strikes
last = None
for t in np.arange(0, 4.6, 1 / 30):
    v = shots.lampB(t)
    if last is not None and abs(v - last) > .3: put('fx', tick(3400, .005), F(t), -27, .45, .6)
    last = v
# drips
def drip(f):
    m = int(.22 * SR); t = np.arange(m) / SR; return (np.sin(2 * np.pi * (f * t + 900 * t * t * 3)) * np.exp(-t / .028) + .3 * norm(hp(noise(m), 3000)) * np.exp(-t / .003))
for k, (x, y, t) in enumerate(shots.RIPPLES): put('fx', drip(980 + 160 * k), F(t), -18 - (k > 1) * 4, (-.2, -.2, .3, .3)[k], .9)
# wristwatch: near only in the close shot; comes back alone at the very end and stops
def wt(k): m = int(.05 * SR); t = np.arange(m) / SR; return (np.sin(2 * np.pi * (4100 if k % 2 else 3500) * t) * np.exp(-t / .004) + .5 * np.sin(2 * np.pi * 1450 * t) * np.exp(-t / .007))
for k, t in enumerate(np.arange(C['watch'] + .05, C['arrival'] - .25, .2)): put('fx', wt(k), t, -23, -.1, .15)
for k, t in enumerate((F(23.62), F(23.82), F(24.02), F(24.22))): put('fx', wt(k), t, -22, -.1, .25)
# ---------------------------------------------------------------- train
ta = np.arange(0, 25, .01); fa = np.array([F(t) for t in ta]); vx = np.array([abs(shots.train_v(t)) for t in ta]); xx = np.array([shots.train_x(t) for t in ta])
keep = np.concatenate([[True], np.diff(fa) > 1e-6]); V = np.interp(T, fa[keep], vx[keep]); X = np.interp(T, fa[keep], xx[keep])
dist = np.abs(X - 1.0); near = np.where(T < 3.3, 0, 1 / (1 + (dist / 7.5) ** 1.6)); approach = curve((0, 0), (3.35, 0), (4.2, .16), (4.9, .45), (5.5, 1), (24, 1)); drive = np.clip(V / 8, 0, 1.2) ** .8 * near * approach
body = norm(lp(noise(), 130)); voice = np.tanh(3 * norm(bp(noise(), 160, 520))) ; grit = norm(bp(noise(), 700, 2600)); gm = 1 + .35 * np.sin(2 * np.pi * np.cumsum(V * .9) / SR)
full(body * drive * gm, 'train', -7, -.1, .3); full(norm(voice) * drive * gm, 'train', -11, 0, .35); full(grit * drive ** 1.3, 'train', -17, .1, .35)
far = norm(bp(noise(), 110, 420)) * curve((0, 0), (3.2, 0), (4.6, .5), (5.6, .15), (6.2, 0), (24, 0)); full(far, 'train', -19, .3, 1.)        # the tunnel breathes before the light comes
wind = np.array([acting.wind(t) for t in ta]); W = np.interp(T, fa[keep], wind[keep]); full(norm(bp(noise(), 350, 1400)) * W, 'train', -17, 0, .3)
def clack():
    m = int(.18 * SR); t = np.arange(m) / SR; return norm(np.sin(2 * np.pi * 92 * t) * np.exp(-t / .05) + .8 * np.sin(2 * np.pi * 410 * t) * np.exp(-t / .02) + .5 * bp(noise(m), 1200, 3800) * np.exp(-t / .008))
px = None
for i, t in enumerate(ta):
    if 4.3 < t < 7.66:
        c = np.floor(xx[i] / 1.9)
        if px is not None and c != px:
            g = 1 / (1 + (abs(xx[i] - 1) / 8) ** 1.5); put('train', clack(), F(t), -16 + 20 * np.log10(g + .02), .1, .5); put('train', clack(), F(t) + .5 / max(vx[i], 1.5), -19 + 20 * np.log10(g + .02), -.1, .5)
        px = c
sq = curve((0, 0), (F(5.9), 0), (F(6.6), .5), (F(7.3), 1), (F(7.62), .55), (F(7.70), 0), (24, 0)); wob = 1 + .004 * np.sin(2 * np.pi * 5.3 * T) - .05 * curve((0, 0), (F(6.6), 0), (F(7.66), 1), (24, 1))
ph = 2 * np.pi * np.cumsum(wob) / SR; full((np.sin(1980 * ph) + .6 * np.sin(2655 * ph + 1) + .35 * np.sin(3310 * ph)) * sq * (.7 + .3 * norm(lp(noise(), 30))), 'train', -31, -.2, .6)
def hiss(d, lo=1500, hi=9000): m = int(d * SR); return norm(bp(noise(m), lo, hi)) * env(m, .02, d * .35)
put('train', hiss(.9), F(7.66), -21, 0, .5)
def thud(f, d, br=.5): m = int(.5 * SR); t = np.arange(m) / SR; return norm(np.sin(2 * np.pi * (f * t - f * .25 * t * t)) * np.exp(-t / d) + br * norm(bp(noise(m), 200, 900)) * np.exp(-t / (d * .4)) + .3 * br * norm(bp(noise(m), 1500, 5000)) * np.exp(-t / .006))
put('train', thud(74, .11), F(7.68), -13, 0, .5)
idle = sum(a * np.sin(2 * np.pi * f * T + p) for f, a, p in ((118, .5, 0), (236, .4, 1), (237.5, .3, 2), (354, .22, 0), (590, .1, 1))) + .5 * norm(bp(noise(), 200, 900)); full(norm(idle) * curve((0, 0), (F(7.4), 0), (F(8.0), 1), (24, 1)) * (.55 + .45 * inside) * hush, 'train', -27, 0, .1)
cab = np.array([shots.cabin(t) for t in ta]); cb = np.interp(T, fa[keep], cab[keep]); inh = sum(a * np.sin(2 * np.pi * f * T) for f, a in ((200, .4), (400, .4), (600, .3), (1000, .22), (1400, .1))); full((norm(inh) + .3 * norm(fizz)) * cb * np.maximum(inside, (T > C['window']) * .8) * np.maximum(hush, .3), 'amb', -32, .1, .1)
for t in (23.05, 23.13, 23.28, 23.51): put('fx', tick(2400, .01), F(t), -19, -.2, .3)
# ---------------------------------------------------------------- doors
def slide(t0, t1, g):
    m = int((t1 - t0) * SR); u = np.linspace(0, 1, m); e = np.sin(np.pi * np.clip(u * 1.02, 0, 1)) ** .5; r = (norm(bp(noise(m), 180, 700)) + .4 * norm(bp(noise(m), 1800, 5200))) * e * (1 + .3 * np.sin(2 * np.pi * 23 * u * (t1 - t0))); put('fx', norm(r), t0, g, -.15, .3)
put('fx', thud(210, .03, 1.), F(8.40), -15, -.15, .3); put('fx', hiss(.5, 2200, 9000), F(8.42), -22, -.15, .3); slide(F(8.60), F(9.36), -19); put('fx', thud(120, .06, .8), F(9.34), -12, -.15, .35); put('fx', thud(150, .04, .8), F(9.48), -21, -.15, .35)
put('fx', hiss(.45, 2200, 9000), F(21.02), -23, -.15, .3); slide(F(21.05), F(22.90), -20); put('fx', thud(96, .10, .9), F(22.92), -9, -.1, .45); put('fx', thud(260, .025, 1.), F(22.99), -17, -.1, .3)
# ---------------------------------------------------------------- footsteps: concrete outside, hollow metal inside
def step(metal, soft):
    m = int(.30 * SR); t = np.arange(m) / SR; f = 165 if metal else 120; x = np.sin(2 * np.pi * f * t) * np.exp(-t / (.05 if metal else .025)) + .9 * norm(bp(noise(m), 300, 1300)) * np.exp(-t / .018) + .5 * norm(bp(noise(m), 2500, 13000)) * np.exp(-t / .008)
    if metal: x += .35 * np.sin(2 * np.pi * 437 * t) * np.exp(-t / .06)
    s = np.zeros(m); q = int(.055 * SR); s[q:] = x[:-q] * .5; return norm(x + s) * (.55 if soft else 1)
for (f, a, b, x, y, yw, l) in acting.STEPS:
    if b < 20.6: put('fx', step(y > -.05, l < .05), F(b - .03), -18, .1, .35 if y < 0 else .2)
for (i, tr) in enumerate(acting.W2.tr):
    for s in tr[1:]: put('fx', step(False, True), F(s[1] - .02), -17, .15, .4)
put('fx', norm(bp(noise(int(.5 * SR)), 900, 4200)) * np.hanning(int(.5 * SR)), 2.05, -33, 0, .1); put('fx', norm(bp(noise(int(.35 * SR)), 900, 4200)) * np.hanning(int(.35 * SR)), 3.62, -34, 0, .1)   # sleeve
# breath, close in the portrait and on the platform
def breath(d, up): m = int(d * SR); u = np.linspace(0, 1, m); e = np.sin(np.pi * u) ** 1.3; return norm(bp(noise(m), 500 if up else 380, 2600 if up else 1700)) * e
for t, d, u, g in ((16.62, .42, 1, -23), (17.10, .5, 0, -25), (20.0, .32, 1, -27), (21.6, .4, 1, -26), (22.1, .45, 0, -27)): put('fx', breath(d, u), F(t), g, .1, .2)
# ---------------------------------------------------------------- tension: almost nothing until he sees the figure
ten = curve((0, 0), (F(13.7), 0), (F(15.0), .45), (F(16.5), .8), (F(17.9), 1), (F(18.4), .55), (F(19.0), .6), (F(19.7), 1), (F(20.7), .8), (F(22.9), .9), (F(23.05), .35), (F(23.6), .30), (24, 0))
dr = sum(a * np.sin(2 * np.pi * f * T + .7 * np.sin(2 * np.pi * r * T)) for f, a, r in ((55, .5, .1), (58.3, .42, .13), (110.6, .5, .09), (116.5, .45, .07), (233, .42, .11), (329.6, .34, .08), (349.2, .32, .06), (466, .16, .12), (698, .10, .15))); dr = np.tanh(1.4 * dr / 2.2)
edge = norm(hp(np.tanh(4 * dr), 260, 4)); full(dr * ten, 'mus', -21, 0, .3); full(edge * ten, 'mus', -23, .1, .4)      # overtones carry the drone on a phone speaker
bow = norm(bp(noise(), 640, 760, 1) * (.6 + .4 * np.sin(2 * np.pi * .7 * T)) + .5 * bp(noise(), 1700, 2500)); full(bow * ten ** 1.5, 'mus', -27, -.2, .7)
gl = sum(a * np.sin(2 * np.pi * f * T + 2 * np.sin(2 * np.pi * r * T)) for f, a, r in ((932.3, .5, .21), (987.8, .5, .17), (1479.9, .25, .13), (1568, .22, .19))); full(gl * curve((0, 0), (F(14.6), 0), (F(16.2), .30), (F(17.8), .4), (F(18.9), .25), (F(19.7), 1.), (F(20.6), .6), (F(22.3), .5), (F(22.86), 1.1), (F(23.06), .5), (F(23.9), .28), (24, 0)), 'mus', -28.5, .05, .8)
def swell(d): m = int(d * SR); u = np.linspace(0, 1, m); return norm(bp(noise(m), 200, 1100) * .6 + np.sin(2 * np.pi * 92 * np.arange(m) / SR)) * u ** 3
put('mus', swell(.9), F(14.85) - .9, -21, 0, .5); put('mus', thud(70, .22, 1.0), F(14.85), -15, 0, .7)
put('mus', swell(.8), C['back'] - .8, -19, 0, .4); put('mus', thud(74, .24, 1.2), C['back'], -11.5, 0, .7)
def heart(g, t): put('mus', thud(74, .06, 1.1), t, g - 2, 0, .1); put('mus', thud(82, .045, 1.0), t + .19, g - 6, 0, .1)
for k, t in enumerate((16.7, 17.55, 18.45, 19.35, 20.2)): heart(-17 + k * .4, F(t))
# ---------------------------------------------------------------- space + master
def ir(d, lo, hi): m = int(d * SR); t = np.arange(m) / SR; return np.stack([bp(noise(m), lo, hi) * np.exp(-t / (d * .22)) * np.minimum(1, t / .012) for _ in range(2)], 1)
I = ir(2.6, 180, 4200); I /= np.sqrt((I ** 2).sum(0)); wet = np.stack([fftconvolve(send[:, c], I[:, c])[:n] for c in range(2)], 1); wetg = (.55 * outside + .16 * inside)[:, None] * np.maximum(hush, .5)[:, None]
mix = bus['amb'] + bus['train'] + bus['fx'] + bus['mus'] + wet * wetg
mix = np.stack([hp(mix[:, c], 32) + .45 * bp(mix[:, c], 1800, 4200) + .5 * hp(mix[:, c], 6000) for c in range(2)], 1); mix *= curve((0, .3), (.02, 1), (23.55, 1), (23.97, 0), (24, 0))[:, None]
def limiter(x, th):
    p = np.abs(x).max(1); w = int(.004 * SR); from scipy.ndimage import maximum_filter1d, uniform_filter1d
    g = np.minimum(1, th / (maximum_filter1d(p, 2 * w + 1) + 1e-9)); return x * uniform_filter1d(g, w)[:, None]
import subprocess, re
def lufs(x):
    wavfile.write('out/_t.wav', SR, (np.clip(x, -1, 1) * 32767).astype(np.int16)); o = subprocess.run('ffmpeg -hide_banner -nostats -i out/_t.wav -af ebur128=peak=true -f null -'.split(), capture_output=True, text=True).stderr; q = o[o.rindex('Summary'):]
    return float(re.search(r'I:\s+(-?[\d.]+)', q)[1]), float(re.search(r'LRA:\s+(-?[\d.]+)', q)[1]), float(re.search(r'Peak:\s+(-?[\d.]+)', q)[1])
x = mix / np.abs(mix).max() * .5
for _ in range(4): L, R, P = lufs(x); x = limiter(x * db(-14.5 - L), db(-1.8))
print('LUFS %.1f  LRA %.1f  TP %.1f' % lufs(x)); wavfile.write('out/soundtrack.wav', SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))
