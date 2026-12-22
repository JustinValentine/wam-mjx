"""The slow tour: the built-in excitation's path at a fraction of its speed, there and back.

    python experiments/make_tour.py [--arm slax] [--slow 12] [--wrist]

writes experiments/out/<arm>/tour.txt (t q1-q4 dq1-dq4 at 100 Hz) and tour.json. About 8 min.

Why: the slow friction tests sit at one pose, and the fast excitation cannot separate friction
from the rest. Here the arm passes every point of a path through its whole workspace twice, at the
same slow speed in opposite directions. The mean of the two passes has no friction in it: it is
the standing torque (gravity, offsets, anything that depends on where the arm is). Half their
difference is the friction alone, at every pose and load. analyse_tour.py does both.

The path is the one the built-in excitation run follows (robot/wam_excitation LOG), so the arm
has already swept it; run that first. Played again with a known mass on the tool, the difference
of the standing torques is that mass's weight through each joint: the torque unit of every joint
that carries it (analyse_tour.py --payload).

--wrist: J5-J7 also move, slowly, +-0.4 rad (t q1-q7 dq1-dq7; needs a 7-DOF arm). Then the wrist
joints get a friction level and, with a payload, a
torque unit too.
"""
import argparse
import os

import numpy as np

from common import EXC_PERIOD, builtin_excitation, need_wrist, out_dir, write

RAMP = 3.0        # s to reach the tour's speed
PAUSE = 2.0       # s at rest before turning back
WRIST_AMP = 0.4   # rad
WRIST_CYCLES = (3, 4, 5)   # J5-J7 cycles per lap of the path


def path(s, wrist=False):
    """Joint angles (n, 4 or 7) at path time s (s of the built-in excitation; periodic)."""
    q, _ = builtin_excitation(s)
    if wrist:
        w = WRIST_AMP * np.sin(np.multiply.outer(s, 2 * np.pi * np.array(WRIST_CYCLES) / EXC_PERIOD))
        q = np.concatenate([q, w], 1)
    return q


def schedule(slow, T=0.01):
    """Path time s(t) of the whole file: forward over [0, period] at 1/slow, a pause, and back.
    Returns t, s and the cruise windows (t0, t1, s at t0, ds/dt) of the two passes."""
    v = 1.0 / slow
    d = 0.5 * v * RAMP                                   # path time covered by a ramp
    cruise = EXC_PERIOD / v
    t1 = np.arange(0.0, RAMP + cruise + RAMP + T / 2, T)
    speed = v * np.clip(np.minimum(t1, t1[-1] - t1) / RAMP, 0.0, 1.0)
    speed = v * 0.5 * (1 - np.cos(np.pi * speed / v))    # smooth ends
    s1 = -d + np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * T)])
    hold = np.full(int(PAUSE / T), s1[-1])
    s = np.concatenate([s1, hold, s1[::-1]])
    t = np.arange(len(s)) * T
    tb = t1[-1] + PAUSE + T
    wins = [dict(direction=1, t0=RAMP, t1=RAMP + cruise, s0=float(np.interp(RAMP, t1, s1)), rate=v),
            dict(direction=-1, t0=tb + RAMP, t1=tb + RAMP + cruise, s0=float(np.interp(RAMP + cruise, t1, s1)), rate=-v)]
    return t, s, wins


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--slow', type=float, default=12.0, help='how many times slower than the excitation (default 12)')
    ap.add_argument('--wrist', action='store_true', help='move J5-J7 too (a 7-joint file)')
    a = ap.parse_args()
    if a.wrist:
        from wam_sim.arm import Arm
        need_wrist(Arm(a.arm), 'make_tour.py --wrist')
    t, s, wins = schedule(a.slow)
    q = path(s, a.wrist)
    dq = np.gradient(q, t, axis=0)
    name = 'tour_wrist' if a.wrist else 'tour'
    out = os.path.join(out_dir(a.arm), name + '.txt')
    centre = [float(x) for x in q[0]] + [0.0] * (7 - q.shape[1])
    write(out, t, q, dq, 'slow tour, the excitation path at 1/%g speed, there and back' % a.slow,
          dict(kind='tour', slow=a.slow, wrist=a.wrist, period=EXC_PERIOD, passes=wins, centre=centre))
    print('%s: %.1f min, peak speed %s rad/s' % (out, t[-1] / 60, np.abs(dq).max(0).round(3)))
    print('check it first:  python experiments/check.py --arm %s %s' % (a.arm, name))


if __name__ == '__main__':
    main()
