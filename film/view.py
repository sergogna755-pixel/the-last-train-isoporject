"""Fixed high three-quarter camera. Rays descend ~52 degrees below horizontal; X (along the track) runs exactly 1:1 on the
pixel grid, Y runs 3:2, Z is vertical. K = art pixels per metre along X. Only K and the integer pan change between shots."""
import numpy as np
class View:
    def __init__(s, K, at, px, W=180, H=320, e=1.0, f=1.0, flip=1):
        s.K, s.W, s.H, s.e, s.f, s.s = K, W, H, e, f, flip
        s.at, s.px = np.array(at, float), px
        y = f / (2 * e); s.dir = np.array([flip * 1.2 * y, flip * y, -1.0], np.float32)
        s.true = 1.58 * K                                  # px per metre across the view direction
    def pan(s, dx, dy):
        v = View(s.K, s.at, (s.px[0] + dx, s.px[1] + dy), s.W, s.H, s.e, s.f, s.s); return v
    def project(s, p):
        p = np.asarray(p, float); q = p - s.at
        u = s.K * s.s * (q[..., 0] - 1.2 * q[..., 1]) + s.px[0]
        v = -s.K * (s.e * s.s * (q[..., 0] + .8 * q[..., 1]) + s.f * q[..., 2]) + s.px[1]
        return np.stack([u, v], -1)
    def rays(s, ztop=6.0):
        jj, ii = np.mgrid[0:s.H, 0:s.W]
        u = (ii + .5 - s.px[0]) / s.K; v = -(jj + .5 - s.px[1]) / s.K
        dz = ztop - s.at[2]; Bv = u; Av = (v - s.f * dz) / s.e
        y = (Av - Bv) / 2; x = Bv + 1.2 * y
        o = np.empty((s.H * s.W, 3), np.float32)
        o[:, 0] = (s.s * x + s.at[0]).ravel(); o[:, 1] = (s.s * y + s.at[1]).ravel(); o[:, 2] = ztop
        return o
    def depth(s, p):
        """ray parameter-like depth: bigger = farther from camera"""
        p = np.asarray(p, float); return 6.0 - p[..., 2]
