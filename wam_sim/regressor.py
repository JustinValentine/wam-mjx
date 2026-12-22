"""The dynamics of links 1-4, linear in their parameters: tau = Y(q, dq, ddq) delta.

delta holds ten numbers per link, about its DH frame: Lxx Lxy Lxz Lyy Lyz Lzz, m c, m (complete.to_delta).
Only 22 of the 40 columns are independent (BASE); the fit identifies those. native/regressor_W.h is the
same for a C++ controller.
"""
import numpy as np

GRAVITY = 9.81
ALPHA, LENGTH, OFFSET = np.array([-1, 1, -1, 1]) * np.pi / 2, (0.0, 0.0, 0.045, -0.045), (0.0, 0.0, 0.55, 0.0)     # DH, every WAM
BASE = [3, 10, 11, 12, 13, 14, 16, 18, 20, 21, 22, 23, 24, 26, 28, 30, 31, 32, 33, 34, 36, 38]


def Y(q, dq, ddq):
    """(n, 4, 40): joint torque per unit of each parameter, from (n, 4) positions, velocities, accelerations."""
    q, dq, ddq = (np.atleast_2d(np.asarray(x, float)) for x in (q, dq, ddq))
    n = len(q)
    out, zero, one = np.zeros((n, 4, 40)), np.zeros(n), np.ones(n)
    R, o, w, dw = np.broadcast_to(np.eye(3), (n, 3, 3)), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    acc = np.tile([0.0, 0.0, GRAVITY], (n, 1))                    # gravity as an upward acceleration of the base
    axes = []
    for i in range(4):
        z = R[:, :, 2]
        axes.append((z, o))
        v, a = dq[:, i:i + 1], ddq[:, i:i + 1]
        dw = dw + a * z + v * np.cross(w, z)
        w = w + v * z
        c, s, ca, sa = np.cos(q[:, i]), np.sin(q[:, i]), np.cos(ALPHA[i]), np.sin(ALPHA[i])
        step = np.einsum('nij,nj->ni', R, np.stack([LENGTH[i] * c, LENGTH[i] * s, OFFSET[i] * one], 1))
        R = R @ np.array([[c, -s * ca, s * sa], [s, c * ca, -c * sa], [zero, sa * one, ca * one]]).transpose(2, 0, 1)
        o = o + step
        acc = acc + np.cross(dw, step) + np.cross(w, np.cross(w, step))
        wl, dl = np.einsum('nji,nj->ni', R, w), np.einsum('nji,nj->ni', R, dw)       # in the link's frame
        f, m = np.zeros((n, 3, 10)), np.zeros((n, 3, 10))         # force, and moment about the link's origin
        for k, (r, t) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
            L = np.zeros((3, 3))
            L[r, t] = L[t, r] = 1.0
            m[:, :, k] = np.einsum('nij,nj->ni', R, dl @ L + np.cross(wl, wl @ L))
        for k in range(3):
            h = R[:, :, k]
            f[:, :, 6 + k] = np.cross(dw, h) + np.cross(w, np.cross(w, h))
            m[:, :, 6 + k] = np.cross(h, acc)
        f[:, :, 9] = acc
        for j, (zj, oj) in enumerate(axes):
            out[:, j, 10 * i:10 * i + 10] = np.einsum('ni,nik->nk', zj, m + np.cross((o - oj)[:, :, None], f, axis=1))
    return out


def W_rb(q, dq, ddq):
    """(n, 4, 22): the independent columns."""
    return Y(q, dq, ddq)[:, :, BASE]
