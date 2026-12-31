"""python render.py --frames a:b | --stills 0,40,... | --all"""
import argparse, os, sys, time
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--frames'); ap.add_argument('--stills'); ap.add_argument('--all', action='store_true'); ap.add_argument('--out', default='out/frames'); a = ap.parse_args()
    if a.all:
        import subprocess; os.makedirs(a.out, exist_ok=True); env = dict(os.environ, OMP_NUM_THREADS='1'); n = 720; w = 8; t = time.time()
        jobs = [f'{k}:{k + 60}' for k in range(0, n, 60)]; run = []
        while jobs or run:
            run = [p for p in run if p.poll() is None or (p.returncode and sys.exit(f'failed {p.args}'))]
            while jobs and len(run) < 4: run.append(subprocess.Popen([sys.executable, 'render.py', '--frames', jobs.pop(0), '--out', a.out], env=env))
            time.sleep(.1)
        print('rendered', n, 'frames in', round(time.time() - t), 's'); sys.exit()
    from film import shots; from film.render import PAL; from PIL import Image; import numpy as np
    if a.stills:
        fs = [int(x) for x in a.stills.split(',')]; ims = [np.repeat(np.repeat(PAL[shots.frame(f)], 3, 0), 3, 1) for f in fs]; per = 5; rows = []
        for r in range(0, len(ims), per):
            row = ims[r:r + per]; row += [np.zeros_like(ims[0])] * (per - len(row) if len(ims) > per else 0); rows.append(np.concatenate([np.pad(i, ((0, 6), (0, 6), (0, 0)), constant_values=70) for i in row], 1))
        Image.fromarray(np.concatenate(rows)).save('out/stills.png')
    else:
        i, j = map(int, a.frames.split(':')); os.makedirs(a.out, exist_ok=True)
        for f in range(i, min(j, shots.N)): Image.fromarray(PAL[shots.frame(f)]).save(f'{a.out}/{f:04d}.png', compress_level=1)
