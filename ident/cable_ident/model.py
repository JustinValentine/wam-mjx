"""The rigid-body regressor (wam_sim/regressor.py), the cable transmission, and the friction elements."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..')))
from wam_sim.regressor import W_rb  # noqa: E402,F401

# J1-J4 block of j2mp: motor angle = TM q. Motors 2 and 3 drive J2 and J3 through the cable differential.
# These are the standard WAM's; pipeline.load puts the arm's own here.
TM = np.array([[-42.0, 0.0, 0.0, 0.0],
               [0.0, 28.25, -16.8155, 0.0],
               [0.0, -28.25, -16.8155, 0.0],
               [0.0, 0.0, 0.0, -18.0]])

# regressor_W.h columns: viscous and Coulomb friction (modelled here instead) and the rest
FC_COLS = [2, 11, 20, 29]
FV_COLS = [1, 10, 19, 28]
RB_COLS = [c for c in range(30) if c not in FC_COLS + FV_COLS]

# Jenkins elements: slip displacements. Motor side: at least five encoder
# counts (2 pi / 4096 rad each) so a joint toggling a count at rest does not
# flip an element; joint side (J2, J3): the same divided by the J2 ratio.
COUNT = 2 * np.pi / 4096
MOTOR_DELTAS = (7.7e-3, 1.6e-2, 3.2e-2, 6.4e-2, 0.13, 0.26)
JOINT_DELTAS = tuple(d / 28.25 for d in MOTOR_DELTAS)


def jenkins(x, deltas):
    """Jenkins (Maxwell-slip) elements on displacement x (n, m): spring
    deflection / delta, in [-1, 1], (n, m, K). Driven by increments, as the
    controller runs them (zero state at the first sample)."""
    x = np.asarray(x, dtype=float)
    n, m = x.shape
    d = np.asarray(deltas, dtype=float)[None, :]
    st = np.zeros((m, d.shape[1]))
    out = np.zeros((n, m, d.shape[1]))
    dx = np.vstack([np.zeros((1, m)), np.diff(x, axis=0)])
    for i in range(n):
        st = np.clip(st + dx[i][:, None], -d, d)
        out[i] = st
    return out / d


def motor_to_joint(F):
    """Motor-space columns (n, 4 motors, k) -> joint torques (n, 4, 4k)."""
    n, m, k = F.shape
    out = np.zeros((n, 4, m * k))
    for mm in range(m):
        out[:, :, mm * k:(mm + 1) * k] = TM[mm][None, :, None] * F[:, mm, None, :]
    return out
