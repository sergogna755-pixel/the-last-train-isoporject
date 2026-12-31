"""numeric QC of the rendered film: palette purity, foot sliding, door symmetry, the double's stillness, cut continuity"""
import sys, numpy as np; from PIL import Image
sys.path.insert(0, '.'); from film import shots, acting, train
fr = [np.array(Image.open(f'out/frames/{f:04d}.png').convert('RGB')) for f in range(shots.N)]
A = np.stack(fr); cols = np.unique(A.reshape(-1, 3), axis=0); print('frames', A.shape, 'colours in film', len(cols))
# feet: a planted foot must not move while planted
def slide(fn, t0, t1):
    P = [fn(t)['feet_world'] for t in np.arange(t0, t1, 1 / 30)]; worst = 0
    for k in (0, 1):
        q = np.array([(p[k][0], p[k][1], p[k][2]) for p in P]); d = np.hypot(*np.diff(q[:, :2], axis=0).T); g = (q[1:, 2] < 1e-4) & (q[:-1, 2] < 1e-4); worst = max(worst, d[g].max() if g.any() else 0)
    return worst
print('planted-foot slide, m/frame:', round(slide(acting.man, 0, 20.7), 5), round(slide(acting.man, 20.75, 24), 5))
D = np.array([shots.door(t) for t in np.arange(8, 24, 1 / 30)]); print('door range', D.min().round(3), D.max().round(3), 'max step/frame', np.abs(np.diff(D)).max().round(3))
v = np.array([shots.train_v(t) for t in np.arange(4.8, 7.7, .1)]); print('train speed m/s', np.abs(v[::4]).round(2))
X = np.array([shots.train_x(t) for t in np.arange(4.8, 9, 1 / 30)]); print('train final offset', X[-1].round(4), 'overshoot', X.min().round(3))
# frame-to-frame change: dead stretches and single-frame spikes that are not cuts
d = np.array([(A[i] != A[i - 1]).any(-1).mean() for i in range(1, len(A))]); cuts = set(shots.CUTS)
print('non-cut spikes >30%:', [(i + 1, round(float(x), 2)) for i, x in enumerate(d) if x > .30 and i + 1 not in cuts][:40]); s = 0; worst = (0, 0)
for i, x in enumerate(d): s = s + 1 if x < .0004 else 0; worst = max(worst, (s, i + 1))
print('longest nearly frozen run (frames, end):', worst)
