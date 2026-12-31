"""Abandoned underground station. World metres: X along the track (away from camera), Y toward the train side, Z up.
Platform top z=0, platform edge y=0, track bed z=-1.1, tunnel portal at x=XE."""
import numpy as np
from .mats import M
from .core import CAM, SHD, REF, ALL, GLS
XE = 8.6; WALLY = 4.3; COLX = (-8.4, -3.1, 2.9, 7.4); COLY = -4.55
LAMPS = [(-7.2, -2.6), (-3.2, -2.6), (.80, -2.30), (5.1, -2.6)]    # hanging fluorescent fixtures (centre x, y); z=3.05
LZ = 3.05
def build(S):
    b = S.box; m = M; ids = {}
    # platform
    b(-16, -7.4, -1.1, XE, -.62, 0, m['FLOOR']); b(-16, -.62, -1.1, XE, -.18, 0, m['TACT']); b(-16, -.18, -1.1, XE, 0, .0, m['EDGE'])
    b(-16, -7.42, -.16, XE, -7.4, 0, m['EDGE'])
    # beds
    b(-16, 0, -1.4, 22, 4.4, -1.1, m['BED']); b(-16, -12, -1.4, XE + 4, -7.4, -1.1, m['BED'])
    for y0 in (.85, 2.29, -8.6, -10.04):
        x1 = 22 if y0 > 0 else XE
        b(-16, y0 - .04, -1.1, x1, y0 + .04, -.92, m['RAIL'])
    for i, x in enumerate(np.arange(-15.7, 21, .66)):
        b(x, .45, -1.1, x + .24, 2.7, -1.04, m['SLEEPER'])
        if x < XE: b(x, -10.5, -1.1, x + .24, -8.1, -1.04, m['SLEEPER'])
    b(-16, 3.35, -1.1, 22, 3.47, -.85, m['CABLE'])                                             # third rail cover
    # far wall
    b(-16, WALLY, -1.1, XE, WALLY + .4, 5.2, m['WALL'])
    for x in (-10.9, -6.4, -1.9, 2.6, 7.1): b(x - .28, WALLY - .22, -1.1, x + .28, WALLY, 5.2, m['CONC'])
    for z, r in ((3.62, .075), (3.90, .055), (4.55, .11)):
        b(-16, WALLY - .34, z - r, XE, WALLY - .34 + 2 * r, z + r, m['PIPE'])
        for x in np.arange(-15, XE, 1.5): b(x, WALLY - .36, z - r - .03, x + .07, WALLY, z + r + .03, m['LBODY'])
    for k, (z0, sag, per) in enumerate(((3.25, .16, 2.25), (3.12, .24, 2.25))):                # cable runs sagging between hooks
        for x in np.arange(-14, XE - .2, .16):
            z = z0 - sag * 4 * ((x / per) % 1) * (1 - (x / per) % 1); b(x, WALLY - .12, z - .03, x + .165, WALLY - .06, z + .03, m['CABLE'])
    b(-5.2, WALLY - .28, .9, -4.3, WALLY, 2.5, m['CAB']); b(-4.6, WALLY - .22, 2.5, -4.52, WALLY - .14, 3.6, m['PIPE'])
    ids['led'] = b(-4.62, WALLY - .31, 2.2, -4.52, WALLY - .28, 2.3, m['WLAMP'], flags=CAM | REF)
    b(.0, WALLY - .06, .75, 1.5, WALLY, 2.7, m['POSTER']); b(4.0, WALLY - .06, .75, 5.5, WALLY, 2.7, m['POSTER']); b(-9.4, WALLY - .06, .75, -7.9, WALLY, 2.7, m['POSTER'])
    b(5.9, WALLY - .1, 2.4, 6.6, WALLY, 3.0, m['GRATE'])
    # end wall with arched portals
    b(XE, .02, -1.1, XE + .55, WALLY, 5.2, m['CONC'], hole=1, h=(1.62, 1.62, 1.75, -1.1, 1.05))
    b(XE, -7.4, 0, XE + .4, .02, 5.2, m['WALL']); b(XE, -12, -1.1, XE + .4, -7.4, 5.2, m['CONC'])
    b(XE - .1, -.02, -1.1, XE, .1, 3.7, m['CONC'])
    b(XE + .55, -.3, -1.1, 22, .0, 3.6, m['TUNNEL'], flags=SHD); b(XE + .55, 3.24, -1.1, 22, 3.3, 3.4, m['TUNNEL']); b(XE + .55, -.3, 3.4, 22, 3.6, 3.7, m['TUNNEL'], flags=SHD)
    for x in np.arange(XE + 1.2, 21, 1.2): b(x, 3.12, -1.1, x + .16, 3.24, 3.39, m['CONC'])
    # practical lamps
    ids['bulk'] = b(XE - .12, 3.52, 2.35, XE, 3.78, 2.62, m['WLAMP'], flags=CAM | REF); b(XE - .16, 3.46, 2.62, XE, 3.84, 2.68, m['LBODY'])
    ids['bulk2'] = b(-7.2, WALLY - .14, 2.45, -6.95, WALLY, 2.7, m['WLAMP'], flags=CAM | REF)
    # clock on the end wall above the platform
    b(XE - .16, -1.55, 2.55, XE, -.65, 3.45, m['LBODY']); ids['clock'] = b(XE - .18, -1.48, 2.62, XE - .16, -.72, 3.38, m['CLOCK'], flags=CAM | REF)
    # vending machine + ticket cabinet against the end wall
    b(XE - .75, -3.15, 0, XE, -2.05, 1.95, m['VBODY']); ids['vend'] = b(XE - .78, -3.05, .55, XE - .75, -2.15, 1.80, m['VFRONT'], flags=CAM | REF)
    b(XE - .5, -4.5, 0, XE, -3.55, 1.7, m['CAB'])
    # columns (cut at 2.9 m: the ceiling is lifted off for the camera)
    for x in COLX:
        b(x - .3, COLY - .3, 0, x + .3, COLY + .3, 2.9, m['COL']); b(x - .36, COLY - .36, 0, x + .36, COLY + .36, .12, m['CONC'])
        b(x - .3, COLY - .3, 2.9, x + .3, COLY + .3, 2.93, m['CUT'], flags=CAM)
    # benches: slats + legs, facing the track
    for x0 in (.35, ):
        x1 = x0 + 1.75; y0 = -4.15
        for k in range(3): b(x0, y0 + k * .16, .42, x1, y0 + k * .16 + .12, .47, m['BENCH'])
        for k in range(2): b(x0, y0 - .06, .58 + k * .17, x1, y0 - .02, .70 + k * .17, m['BENCH'])
        for x in (x0 + .15, x1 - .2): b(x, y0 - .05, 0, x + .06, y0 + .42, .42, m['LBODY']); b(x, y0 - .07, .42, x + .06, y0 - .03, .9, m['LBODY'])
    b(2.15, -3.98, 0, 2.5, -3.63, .72, m['BIN'])
    # fixtures
    for i, (x, y) in enumerate(LAMPS):
        b(x - .80, y - .02, LZ + .02, x + .80, y + .13, LZ + .12, m['LBODY'], flags=CAM | REF)
        for sx in (-.80, .68): b(x + sx, y - .14, LZ - .03, x + sx + .12, y - .02, LZ + .10, m['LBODY'], flags=CAM | REF)
        ids[f'tube{i}'] = b(x - .68, y - .13, LZ - .02, x + .68, y - .03, LZ + .07, m['TUBE'], flags=CAM | REF)
    return ids
