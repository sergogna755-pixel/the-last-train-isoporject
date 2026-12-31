"""Master palette + material ramps (dark -> light, 8 steps). Base colours come from the pixel-iso project
ramps (#141138 #182047 #203755 #284862 #2b6471 #4fd1c5, wood #2c1f1e..#d0b78d, fire #ffb347..#fff6d8, outline #0a0608).
Light never mixes RGB: it moves a pixel along its ramp, and the hue of the strongest lamp picks which ramp."""
import numpy as np
R = {
 # stone / concrete
 'stone_c': '0a0a18 11142c 182047 203755 2d4a63 47687b 7393a0 abc5c4',
 'stone_g': '0a0a18 101d2b 173038 22483f 3b6350 5e8465 8dab82 c3d2a5',
 'stone_w': '0a0a18 1d1828 3a2830 5e4034 8c623c bd8d4a e6bd62 ffe39a',
 # glazed wall tile (paler)
 'tile_c':  '0d0d1f 182047 203755 32506a 4f7082 7a9aa5 a9c3c2 d6e6da',
 'tile_g':  '0d0d1f 16302f 22483f 3b6350 5e8465 8dab82 b7cfa4 e2efcb',
 'tile_w':  '0d0d1f 2c1f1e 5e4034 8c623c bd8d4a e6bd62 ffd98a fff0b8',
 # painted steel, pipes
 'steel_c': '0a0a18 141a30 22304a 354a60 506a7c 7a96a2 abc5c4 e2f3ea',
 'steel_g': '0a0a18 12212a 1e3a3c 31574d 4f7a62 7b9f79 aac596 e2efcb',
 'steel_w': '0a0a18 241c28 45302e 6a483e 9a7044 cc9f55 f0c96e fff0b8',
 # train paint: dark teal body, cream band
 'body_c':  '0a0a18 0f1f33 14364a 1c4f5e 2b6b76 3f918f 74bdb0 bfeadb',
 'body_g':  '0a0a18 0f2430 143c42 1d5550 34745f 5a9a76 90bf90 cfe3b4',
 'body_w':  '0a0a18 1b1f2c 2f3a3a 4b5a48 78794c b09a54 e2c06a ffe39a',
 'cream_c': '11142c 2a3a50 4a6070 74898f a0b3ac cbd6c2 e9efd9 fbfbea',
 'cream_g': '101d2b 2a4342 4a6a5c 749070 9fb589 c8d5a6 e6eec8 f8f8dc',
 'cream_w': '1d1828 4a3a34 7a5c42 a88554 d0ab66 ecce84 fbe6a8 fff6d8',
 # characters: warm man in a cold world
 'skin_c':  '1a1222 33233a 5c3d4c 8f5f5c c48a70 e6b48e f8d9b2 fff3da',
 'skin_g':  '1a1222 33233a 54404a 8a6358 c08f6c e6b98c f4dab0 fff6d8',
 'skin_w':  '1a1222 3f2430 74402f a8623e d8935a f2bd80 ffdca4 fff6d8',
 'hair_c':  '0a0608 120d14 1f171d 32262a 4d3b3c 73605c 9f8f88 c9beb2',
 'hair_g':  '0a0608 120d14 1f171d 32262a 4d3b3c 73605c 9f8f88 c9beb2',
 'hair_w':  '0a0608 180f12 2c1f1e 452e2a 6a483e 967050 c4984f f0c96e',
 'coat_c':  '0f0b16 251a20 44302c 6a4a36 967045 c29a5e e3c587 f8e8bd',
 'coat_g':  '0f0b16 251a20 44302c 6a4c36 987445 c69e58 e6c880 f4ecc0',
 'coat_w':  '0f0b16 2e1b1e 573424 86542c b87c3a e2a84e ffd06a fff0b8',
 'cloth_c': '0a0608 10121e 1a2133 2a354b 41506a 63758a 93a6b0 c4d3d2',
 'cloth_g': '0a0608 10151e 19262e 2a3e40 415c52 638066 93aa84 c4d3a8',
 'cloth_w': '0a0608 17121b 2a2028 45323a 694c42 967050 cc9f55 f0c96e',
 # accents
 'rust_c':  '0f0b16 1f1a2a 38282e 54382f 7a4e34 a06a40 c49058 e2b87c',
 'yell_c':  '1d1828 33302e 565034 80703a b0954a d6b95e efd884 fff0b8',
 'yell_g':  '16201f 2e3a2a 505a34 7c803e a8a64e cfca68 ecea94 fffcc8',
 'seat_c':  '0a0a18 15183a 1f1f52 2f2f6e 45508a 6a7fae 9db4cf d6e6ea',
 'glow_c':  '182047 203755 2b6471 3f918f 74c4bc a8e6d8 dff8ec fbfffa',
 'glow_g':  '16302f 22483f 3b6350 5e8465 8dab82 c3d2a5 e8f2cf fcfff0',
 'glow_w':  '3a2830 6a483e a0622c d98a32 ffb347 ffd06a ffe9a6 fff9e2',
 'void_c':  '07060f 0a0a18 0d0d1f 11142c 182047 203755 2d4a63 47687b',
 'mouth_c': '0a0608 1a0a14 2e1018 4a1a22 6e2a2e 944440 b86a5c d89a86',
 'eye_c':   '1a1222 3a3a48 6a6f78 9aa3a0 c6cbbd e6e8d6 fbfbea fffdf4',
}
for fam in ('rust','seat','mouth','eye','void'):
    for h in 'gw': R.setdefault(f'{fam}_{h}', R[f'{fam}_c'])
R.setdefault('yell_w', '1d1828 3f2c24 6a4a2a 9a6c30 cc963c f0bd50 ffd98a fff0b8')
FAMS = sorted({k[:-2] for k in R}); FAM = {f: i for i, f in enumerate(FAMS)}
_cols = []
def _ix(h):
    if h not in _cols: _cols.append(h)
    return _cols.index(h)
_ix('0a0608')
RAMP = np.zeros((len(FAMS), 3, 8), np.uint8)
for f in FAMS:
    for j, h in enumerate('cgw'):
        RAMP[FAM[f], j] = [_ix(c) for c in R[f'{f}_{h}'].split()]
PAL = np.array([[int(c[i:i+2], 16) for i in (0, 2, 4)] for c in _cols], np.uint8)
NCOL = len(_cols)

def _lab(rgb):
    c = rgb / 255.0; c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]])
    M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .4072426305, -.4329957301]])
    return np.cbrt(c @ M1.T) @ M2.T

def reduce_palette(target=72):
    """Merge near-duplicate colours so the film runs on one controlled palette."""
    global RAMP
    lab = _lab(PAL.astype(float)); alive = list(range(NCOL)); use = np.bincount(RAMP.ravel(), minlength=NCOL).astype(float)
    remap = np.arange(NCOL)
    same = np.zeros((NCOL, NCOL), bool)                     # colours living in one ramp must stay distinct steps
    for r in RAMP.reshape(-1, 8):
        for a in r: same[a, r] = True
    while len(alive) > target:
        A = np.array(alive); D = np.linalg.norm(lab[A][:, None] - lab[A][None], axis=2) + np.eye(len(A)) * 9 + same[np.ix_(A, A)] * 9
        if D.min() > 8: break
        i, j = np.unravel_index(D.argmin(), D.shape); i, j = A[i], A[j]
        if use[i] < use[j]: i, j = j, i
        use[i] += use[j]; remap[remap == j] = i; alive.remove(j); same[i] |= same[j]; same[:, i] |= same[:, j]
    RAMP[:] = remap[RAMP]; return alive
ALIVE = reduce_palette(96)
LUM = _lab(PAL.astype(float))[:, 0]
# one step darker for every colour (used for fades and shadows on finished pixels)
def _darker():
    lab = _lab(PAL.astype(float)); out = np.zeros(NCOL, np.uint8)
    for i in range(NCOL):
        c = [j for j in ALIVE if lab[j, 0] < lab[i, 0] - .045]
        if not c: out[i] = 0; continue
        c = np.array(c); d = (lab[c, 0] - (lab[i, 0] - .10)) ** 2 * 3 + ((lab[c, 1:] - lab[i, 1:] * .85) ** 2).sum(1) * 6
        out[i] = c[d.argmin()]
    return out
DARKER = _darker()
if __name__ == '__main__':
    from PIL import Image
    im = np.zeros((len(FAMS) * 3, 8, 3), np.uint8)
    for f in range(len(FAMS)):
        for h in range(3): im[f * 3 + h] = PAL[RAMP[f, h]]
    Image.fromarray(im).resize((8 * 40, len(FAMS) * 3 * 14), 0).save('out/palette.png'); print(NCOL, len(ALIVE), FAMS)
