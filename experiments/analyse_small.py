"""Friction before it slides, from the small loops (make_slow_tests.py --small: slow_<axis>_C).

    python experiments/analyse_small.py [--arm slax] LOG ...

LOG: the program's logs of the C tests, each with its file's name in its own (e.g.
myarm_slow_j1_C.dat). Each test swings the reference in loops of growing size; the position loop
turns that into a torque swing, and the motor moves from under one encoder count to a few hundred.
Per loop size, over its last two loops:
    torque     half the swing of the commanded torque along the axis, N m
    travel     the motor's swing, encoder counts peak to peak
    stiffness  torque swing over travel, N m/rad at the joint (along the axis): what the friction
               adds to the drive for motions this small
    loss       the area of the torque-travel loop over four times half the travel, N m: the steady
               friction that would lose as much. Near zero while the friction acts as a spring,
               the sliding level once the motor slides.
Beside each, the simulator's on the same file (experiments/out/<arm>/sim/slow_<axis>_C_rigid.npz,
written by check.py). Where the arm is stiffer than the model at a few counts, the model lets small
fast motions through that the arm holds back.
"""
import argparse
import os
import re

import numpy as np

from common import load_log, out_dir, read

COUNT = 2 * np.pi / 4096


def loops(t, q, tau, meta):
    """Per loop size: (level, torque, travel in counts, stiffness, loss), from its last two loops
    (the first carries what the loop before left). Travel and torque are smoothed over 0.2 s first:
    the derivative gain answers every encoder step with a kick of torque that is not friction."""
    u = np.asarray(meta['direction'], float)
    n = len(u)
    w = np.hanning(int(round(0.2 / (t[1] - t[0]))) | 1)
    smooth = lambda y: np.convolve(y, w / w.sum(), 'same')
    x = smooth((q[:, :n] - np.asarray(meta['centre'])[:n]) @ u / (u @ u))      # travel along the axis
    T = smooth(tau[:, :n] @ u)                                                 # torque along it
    out = []
    for p in meta['parts']:
        if p['kind'] != 'small':
            continue
        T4 = (p['t1'] - p['t0']) / (p['cycles'] + 0.5)                         # one loop
        k = (t >= p['t1'] - 0.25 * T4 - 2 * T4) & (t < p['t1'] - 0.25 * T4)    # two whole loops, turn to turn
        xs, Ts = x[k], T[k] - T[k].mean()
        dx, dT = np.ptp(xs), np.ptp(Ts)
        area = abs(np.sum(0.5 * (Ts[1:] + Ts[:-1]) * np.diff(xs))) / 2
        out.append((p['level'], 0.5 * dT, dx * meta['ratio'] / COUNT, dT / dx if dx > 0 else np.inf,
                    area / (2 * dx) if dx > 0 else 0.0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--arm', default='slax')
    a = ap.parse_args()
    out = out_dir(a.arm)
    for path in a.logs:
        m = re.search(r'slow_(j[1-7]|m[2356])_C', os.path.basename(path))
        if not m:
            raise SystemExit('%s: the log\'s name must hold the file it played (slow_j1_C ...)' % path)
        meta = read(os.path.join(out, m.group(0) + '.txt'))[2]
        log = load_log(path)
        arm = loops(log['t'], log['q'], log['tau'], meta)
        simf = os.path.join(out, 'sim', m.group(0) + '_rigid.npz')
        sim = None
        if os.path.exists(simf):
            z = np.load(simf)
            sim = loops(z['t'], z['q'], z['tau'], meta)
        print('%s   (the simulator in brackets)' % m.group(0))
        print('   level   torque N m       travel counts      stiffness N m/rad      loss N m')
        for i, r in enumerate(arm):
            s = sim[i] if sim else (np.nan,) * 5
            print('   %5.2f   %5.2f (%5.2f)   %7.1f (%7.1f)   %8.0f (%8.0f)   %5.2f (%5.2f)' % (
                r[0], r[1], s[1], r[2], s[2], min(r[3], 99999999), min(s[3], 99999999), r[4], s[4]))


if __name__ == '__main__':
    main()
