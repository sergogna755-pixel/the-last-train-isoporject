"""contact strips of part 2 shots: python3 -m tools.strip2 out.png step shot1,shot2"""
import sys, numpy as np; from PIL import Image
from film2 import shots as S
fn, step, names = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','); per = 16; D = {s[0]: round(s[1] * 30) for s in S.SHOTS}
ims = [np.pad(np.array(Image.open(f'out/frames2/{f:04d}.png').convert('RGB')), ((0, 2), (0, 2), (0, 0)), constant_values=80) for n in names for f in range(S.F0[n], S.F0[n] + D[n], step)]
ims += [np.zeros_like(ims[0])] * (-len(ims) % per); Image.fromarray(np.concatenate([np.concatenate(ims[r:r + per], 1) for r in range(0, len(ims), per)])).save(fn)
