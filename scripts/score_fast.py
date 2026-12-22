"""Open-loop torque prediction on runs of the built-in Fourier excitation (robot/wam_excitation LOG:
J1-J4, 250 Hz, the wrist held at zero). The simulator's own model (MuJoCo inverse dynamics of the
built MJCF, the friction elements run along the logged path, the offsets) against the commanded
torque, both through a zero-phase 10 Hz low-pass. Score runs the fit did not use
(wam fit scores the arm's <arm>_excite_check.dat by itself).

    python scripts/score_fast.py [--arm slax] RUN.dat ...

Variants: ours; ours with the arm's offset correction (arm.json offset_add); ours without friction
elements; the stock arm (catalogue inertias, unit 1, no friction or rotors); gravity alone (stock, at rest).
"""
import os
import sys

import jax
import mujoco
import numpy as np
import scipy.signal as ss

jax.config.update('jax_enable_x64', True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from wam_sim import friction, mjcf                      # noqa: E402
from wam_sim.sim import Sim                             # noqa: E402

FC = 10.0


def load(path):
    a = np.loadtxt(path)
    c = a.shape[1] - 1                                     # t q tau of J1-J4, or a file run's t q dq tau of every joint
    k = 5 if c == 8 else 1 + 2 * ((c - 10 * (c % 3 != 0)) // 3)
    return a[:, 0] - a[0, 0], a[:, 1:5], a[:, k:k + 4]


def smooth(x, fs, fc=FC):
    b, a = ss.butter(2, fc / (fs / 2))
    return ss.filtfilt(b, a, x, axis=0)


def inverse(sim, q4, dq4, ddq4):
    """Real-unit joint torques (n, 4) of the built model along a J1-J4 path, wrist at zero."""
    m = sim.model
    d = mujoco.MjData(m)
    qa, da = np.asarray(sim.qadr), np.asarray(sim.dadr)
    out = np.zeros((len(q4), 4))
    for i in range(len(q4)):
        d.qpos[:] = 0
        d.qvel[:] = 0
        d.qacc[:] = 0
        d.qpos[qa[:4]], d.qvel[da[:4]], d.qacc[da[:4]] = q4[i], dq4[i], ddq4[i]
        mujoco.mj_inverse(m, d)
        out[i] = d.qfrc_inverse[da[:4]]
    return out


def score(path, sims, verbose=True):
    t, q, tau = load(path)
    fs = 1.0 / np.median(np.diff(t))
    qs = smooth(q, fs)
    dq = np.gradient(qs, 1 / fs, axis=0)
    ddq = np.gradient(dq, 1 / fs, axis=0)
    y = smooth(tau, fs)
    keep = slice(int(12 * fs), len(t) - int(4.7 * fs))           # as the fit's own score
    ours, stock = sims
    p = ours.params()
    rb = ours.unit * inverse(ours, qs, dq, ddq)
    fr = np.asarray(friction.replay(p.fric, jax.numpy.asarray(q))) + np.asarray(p.fric.offset)
    fr0 = fr - ours.arm.offset_add                               # the fit's own offsets
    rows = {
        'ours': rb + smooth(fr0, fs),
        'ours, with the offset correction': rb + smooth(fr, fs),
        'ours, no friction elements': rb,
        'stock': inverse(stock, qs, dq, ddq),
        'gravity alone (stock)': inverse(stock, qs, 0 * dq, 0 * ddq),
    }
    res = {k: np.sqrt(((y - v)[keep] ** 2).mean(0)) for k, v in rows.items()}
    res['commanded torque rms'] = np.sqrt((y[keep] ** 2).mean(0))
    res['commanded torque rms about its mean'] = y[keep].std(0)
    res['joint speed rms, peak (rad/s)'] = np.concatenate([np.sqrt((dq[keep] ** 2).mean(0)), np.abs(dq[keep]).max(0)])
    if verbose:
        print('%s  (%.0f s scored)' % (os.path.basename(path), (keep.stop - keep.start) / fs))
        for k, v in res.items():
            print('  %-40s %s' % (k, np.round(v, 2)))
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--arm', default='slax')
    a = ap.parse_args()
    sims = (Sim(a.arm), Sim(a.arm, xml=mjcf.build(a.arm, unit=1.0, meshes=False, stock=True), unit=1.0))
    for p in a.runs:
        score(p, sims)


if __name__ == '__main__':
    main()
