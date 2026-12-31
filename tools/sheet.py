"""contact sheet of rendered frames: python tools/sheet.py out.png scale cols f1,f2,... | a:b:step"""
import sys, numpy as np; from PIL import Image
o, z, c, fs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; d = sys.argv[5] if len(sys.argv) > 5 else 'out/frames'
fs = range(*map(int, fs.split(':'))) if ':' in fs else [int(x) for x in fs.split(',')]
ims = [Image.open(f'{d}/{f:04d}.png').convert('RGB') for f in fs]; crop = sys.argv[6] if len(sys.argv) > 6 else None
if crop: x0, y0, x1, y1 = map(int, crop.split(',')); ims = [i.crop((x0, y0, x1, y1)) for i in ims]
w, h = ims[0].size; R = (len(ims) + c - 1) // c; S = Image.new('RGB', (c * (w * z + 4), R * (h * z + 4)), (70, 70, 70))
for k, i in enumerate(ims): S.paste(i.resize((w * z, h * z), 0), ((k % c) * (w * z + 4), (k // c) * (h * z + 4)))
S.save(o); print(S.size)
