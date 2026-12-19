"""Shared by the experiment scripts: where an arm's trajectory files go, and how they are written
and read.

A trajectory file is what robot/wam_excitation plays with --trajectory: one row per sample,
t q1-qN dq1-dqN (N = 4, or 7 on a 7-DOF arm), at a fixed rate; the program interpolates. Beside
each FILE.txt the generators write FILE.json: what the file is (joint or axis, the pose it moves
about, its parts) for the check and the analyses.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, ROOT)

# The program's limits on a file (robot/wam_excitation.cpp: FourierTrajectory bounds, MAX_FILE_SPEED)
LOWER = np.array([-2.4, -1.8, -2.5, -0.8, -0.5, -0.5, -0.5])
UPPER = np.array([2.4, 1.8, 2.5, 3.0, 0.5, 0.5, 0.5])
MAX_SPEED = np.array([1.0] * 4 + [2.0] * 3)          # rad/s
MAX_LAG = 0.1                                         # rad: the program stops if a joint lags this much

# The pose the friction tests and the chirps move about (J1-J4 vertical-plane arm, wrist at zero),
# and the same with J2 off its lower bound for the axes that move J2.
POSE = np.array([1.568, -1.572, -1.568, 1.575, 0.0, 0.0, 0.0])
POSE_J2 = np.array([1.568, -1.45, -1.568, 1.575, 0.0, 0.0, 0.0])


# The built-in excitation of robot/wam_excitation.cpp (FourierTrajectory, J1-J4): 5 harmonics of
# 0.314 rad/s, J4 scaled by 0.8. Kept equal to the program's table by tests/test_experiments.py.
EXC_W = 0.314 * np.arange(1, 6)
EXC_PERIOD = 2 * np.pi / 0.314
EXC_A = np.array([[-0.22453075, -0.06509415, 0.0084825, 0.7463596, 0.04482256],
                  [0.15292831, 0.17945343, 0.13698774, 0.15005761, 0.40428706],
                  [-0.06912397, 0.64039236, 0.41406122, -0.05345818, 0.46419411],
                  [0.27601025, 0.55370932, 0.065848, 0.04071695, 0.41272949]])
EXC_B = np.array([[0.09974301, -0.09950086, 0.77226083, -0.28470714, 0.06468834],
                  [0.0187677, -0.05244391, -0.40604485, 0.43133299, -0.57178278],
                  [-0.12185623, 0.51881781, 0.27173848, 0.15961459, -0.29374854],
                  [0.2251367, -0.29917266, 0.09730888, 0.24762081, 0.07477825]])
EXC_Q0 = np.array([-0.24181945, 0.03114698, -0.08510632, 1.54641938])
EXC_FACTOR = np.array([1.0, 1.0, 1.0, 0.8])


def builtin_excitation(s):
    """J1-J4 angles and velocities (n, 4) of the built-in excitation at times s (s)."""
    ws = np.multiply.outer(np.atleast_1d(s), EXC_W)
    q = EXC_Q0 + (np.sin(ws) / EXC_W) @ EXC_A.T - (np.cos(ws) / EXC_W) @ EXC_B.T
    dq = np.cos(ws) @ EXC_A.T + np.sin(ws) @ EXC_B.T
    return q * EXC_FACTOR, dq * EXC_FACTOR


def out_dir(arm):
    d = os.path.join(HERE, 'out', arm)
    os.makedirs(d, exist_ok=True)
    return d


def write(path, t, q, dq, head, meta, fmt_t='%.3f', fmt_q='%.7f'):
    """FILE.txt (t q dq) and FILE.json (meta). Checks the program's bounds and speed limits."""
    n = q.shape[1]
    assert (q >= LOWER[:n] + 0.05).all() and (q <= UPPER[:n] - 0.05).all(), '%s: within 0.05 rad of the bounds' % path
    speed = np.abs(np.diff(q, axis=0)).max(0) / np.diff(t).min()
    assert (speed <= 0.9 * MAX_SPEED[:n]).all(), '%s: too fast for the program (%s rad/s)' % (path, speed.round(2))
    with open(path, 'w') as f:
        f.write('# %s; t q1-q%d dq1-dq%d\n' % (head, n, n))
        for i in range(len(t)):
            f.write('%s %s %s\n' % (fmt_t % t[i], ' '.join(fmt_q % v for v in q[i]), ' '.join(fmt_q % v for v in dq[i])))
    json.dump(meta, open(path[:-4] + '.json', 'w'), indent=0)


def read(path):
    """(t, q, meta) of a trajectory file."""
    a = np.loadtxt(path)
    n = (a.shape[1] - 1) // 2
    meta = json.load(open(path[:-4] + '.json')) if os.path.exists(path[:-4] + '.json') else {}
    return a[:, 0], a[:, 1:1 + n], meta


def load_log(path):
    """A log of robot/wam_excitation --trajectory: t, q, dq, tau of every joint (cached as .npz)."""
    from wam_sim.logs import load_log as _load
    return _load(path)
