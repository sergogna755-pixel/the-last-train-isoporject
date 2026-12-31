"""part 2: python3 render2.py --frames a:b | --stills f1,f2 | --shot name[:step] | --all"""
import argparse, os, sys, time
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); [ap.add_argument('--' + k) for k in ('frames', 'stills', 'shot')]; ap.add_argument('--all', action='store_true'); ap.add_argument('--out', default='out/frames2'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from film2 import shots; from film.render import PAL; from PIL import Image; import numpy as np
    if a.all:
        import subprocess; env = dict(os.environ, OMP_NUM_THREADS='1'); t = time.time(); jobs = [f'{k}:{min(k + 40, shots.N)}' for k in range(0, shots.N, 40)]; run = []
        while jobs or run:
            run = [p for p in run if p.poll() is None or (p.returncode and sys.exit(f'failed {p.args}'))]
            while jobs and len(run) < 4: run.append(subprocess.Popen([sys.executable, 'render2.py', '--frames', jobs.pop(0), '--out', a.out], env=env))
            time.sleep(.1)
        print('rendered', shots.N, 'frames in', round(time.time() - t), 's'); sys.exit()
    if a.stills or a.shot:
        if a.shot: nm, *st = a.shot.split(':'); d = dict((s[0], s[1]) for s in shots.SHOTS)[nm]; fs = [shots.F0[nm] + k for k in range(0, round(d * 30), int(st[0]) if st else 6)]; z = 2; per = 8
        else: fs = [int(x) if x.isdigit() else shots.F0[x.split('@')[0]] + round(float(x.split('@')[1]) * 30) for x in a.stills.split(',')]; z = 2; per = 8
        ims = [np.repeat(np.repeat(PAL[shots.frame(f)], z, 0), z, 1) for f in fs]; ims += [np.zeros_like(ims[0])] * (-len(ims) % per if len(ims) > per else 0)
        Image.fromarray(np.concatenate([np.concatenate([np.pad(i, ((0, 4), (0, 4), (0, 0)), constant_values=70) for i in ims[r:r + per]], 1) for r in range(0, len(ims), per)])).save('out/stills2.png')
    else:
        i, j = map(int, a.frames.split(':'))
        for f in range(i, min(j, shots.N)): Image.fromarray(PAL[shots.frame(f)]).save(f'{a.out}/{f:04d}.png', compress_level=1)
