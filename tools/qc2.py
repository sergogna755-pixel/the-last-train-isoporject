"""numeric QC of part 2: palette, foot sliding on the ground and on the steps, cuts, frozen stretches, phone brightness per shot, continuity with part 1"""
import sys, numpy as np; from PIL import Image
sys.path.insert(0, '.'); from film2 import shots as S, acting as A; from film.render import PAL
A_ = np.stack([np.array(Image.open(f'out/frames2/{f:04d}.png').convert('RGB')) for f in range(S.N)]); cols = np.unique(A_.reshape(-1, 3), axis=0); print('frames', A_.shape, 'colours', len(cols), 'all in palette', {tuple(c) for c in cols} <= {tuple(c) for c in PAL})
for nm, W, L in (('stairs', A.SW, 1.9), ('emerge', A.EW, 1.1), ('sees', A.SEE, 2.2), ('slip', A.IN, None), ('flee', A.WY, 1.5), ('after', A.WO, 1.5), ('out', A.OW, 1.6), ('last', A.FW, 1.6)):
    ts = np.arange(0, L, 1 / 30) if L else np.arange(10.98, 12.38, 1 / 30); w = 0
    for i in (0, 1):
        q = np.array([W.foot(i, t)[:3] for t in ts], float); 
        if nm == 'stairs': q[:, 2] += [W.bz(t) for t in ts]; g = np.abs(np.diff(q[:, 2])) < 1e-6
        else: g = (q[1:, 2] < 1e-4) & (q[:-1, 2] < 1e-4)
        d = np.hypot(*np.diff(q[:, :2], axis=0).T); w = max(w, d[g].max() if g.any() else 0)
    print(f'{nm:7s} planted-foot slide {w:.4f} m/frame')
d = np.array([(A_[i] != A_[i - 1]).any(-1).mean() for i in range(1, S.N)]); s = 0; worst = (0, 0)
for i, x in enumerate(d): s = s + 1 if x < .0004 else 0; worst = max(worst, (s, i + 1))
print('longest nearly frozen run (frames, end):', worst, '| non-cut spikes >35%:', [(i + 1, S.shot(i + 1)[0], round(float(x), 2)) for i, x in enumerate(d) if x > .35 and i + 1 not in S.CUTS][:30])
lum = (A_ @ np.array([.2126, .7152, .0722])) / 255
for nm, L, _ in S.SHOTS:
    q = lum[S.F0[nm]:S.F0[nm] + round(L * 30)]; print(f'{nm:8s} f{S.F0[nm]:4d} luma {q.mean():.3f}  near-black {100 * (q < .04).mean():4.1f}%  light {100 * (q > .5).mean():4.1f}%  change/frame {100 * d[S.F0[nm]:S.F0[nm] + round(L * 30) - 1].mean():4.1f}%')
f = lambda n: np.array(Image.open(f'out/frames/{n:04d}.png').convert('RGB')); k = S.F0['last'] + int(np.ceil(S.LAMP0 * 30 - 1e-6)); print('part 1 frames inside part 2, identical:', all((A_[a] == f(b)).all() for a, b in [(k + j, j) for j in range(6)] + [(S.F0['pov'] + j, 79 + j) for j in range(24)] + [(S.F0['again'] + j, 79 + j) for j in range(21)])); lit = max(range(700, 720), key=lambda n: f(n).mean()); print('first frame vs part 1 frame', lit, ':', round(100 * float((A_[0] != f(lit)).any(-1).mean()), 2), '% pixels differ')
