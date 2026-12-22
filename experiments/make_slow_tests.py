"""Slow friction tests: steady passes, starts from rest and reversals, one axis per file.

    python experiments/make_slow_tests.py [--arm slax] [AXIS ...]       AXIS: j1 j2 j3 j4 m2 m3 (default: these)
    python experiments/make_slow_tests.py --wrist                       j5 j6 j7 m5 m6
    python experiments/make_slow_tests.py --small [--wrist]             the C files only

writes experiments/out/<arm>/slow_<axis>_<A|B>.txt (t q1-q4 dq1-dq4 at 100 Hz; the wrist's axes
t q1-q7 dq1-dq7) and .json (its parts), to play with robot/wam_excitation --trajectory, one at a time.

Axes: j1-j7 move one joint. The WAM has two cable differentials: motors 2 and 3 drive J2 and J3,
motors 5 and 6 drive J5 and J6. m2, m3, m5 and m6 move the two joints of a differential together so
that only that one motor turns. A differential has friction at its motors and at its joints; only
the joint sweeps and the one-motor sweeps together tell the two apart. The wrist's files need a
7-DOF arm. Two files per axis:
  A  speed ladder: steady passes both ways at 3 ... 200 mrad/s (a pass at 50 mrad/s over the whole
     range first). For the friction against speed and the cogging (fit_cogging.py).
  B  starts and reversals: starts after stops of 0.5, 2, 6 and 20 s, continuing the same way and
     turning back; then turns without a stop, in loops of 1024 down to 64 motor counts and back up;
     then one loop size slowly. For the friction after a reversal (the cable's Jenkins elements).
  C  small loops: turns too small to slide, then just large enough. The reference swings by the
     travel that would raise 0.15 ... 3 times the sliding friction through the position gain, so the
     motor moves from under one encoder count to a few hundred. For the friction's stiffness and loss
     before it slides, which rule how the arm answers small, fast commands (analyse_small.py).
     Made with --small; 3 min.
A and B are 4.5-6 min each. Every move is checked against the program's limits here. The gains
are the arm's of today (arm.json "config_now" if it has one).
"""
import argparse
import os

import numpy as np

from common import POSE, POSE_J2, need_wrist, out_dir, write

DT = 0.01
K = 28.25 / 16.8155
# axis: (pose, direction (joint rad per unit of travel s), sliding friction along it, N m)
AXES = {'j1': (POSE, [1, 0, 0, 0], 1.6), 'j4': (POSE, [0, 0, 0, 1], 0.7),
        'j2': (POSE_J2, [0, 1, 0, 0], 2.1), 'j3': (POSE, [0, 0, 1, 0], 1.7),
        'm2': (POSE_J2, [0, 0.5, -0.5 * K, 0], 1.2), 'm3': (POSE_J2, [0, 0.5, 0.5 * K, 0], 1.2)}
# The wrist (7-joint files). Its friction is not known yet: 0.2 N m is a guess, used only to size the moves.
# Motor 5 turns alone when J5 and J6 move opposite ways, motor 6 when they move together.
WRIST = {'j5': (POSE, [0, 0, 0, 0, 1, 0, 0], 0.2), 'j6': (POSE, [0, 0, 0, 0, 0, 1, 0], 0.2),
         'j7': (POSE, [0, 0, 0, 0, 0, 0, 1], 0.2),
         'm5': (POSE, [0, 0, 0, 0, 0.5, -0.5, 0], 0.2), 'm6': (POSE, [0, 0, 0, 0, 0.5, 0.5, 0], 0.2)}
EVERY = dict(AXES, **WRIST)
AMP = 0.25                      # largest travel either side of the pose, in s


class Track:
    """A speed command built piece by piece, then smoothed (raised cosine) and integrated."""

    def __init__(self):
        self.v, self.blend, self.parts = [], [], []

    def t(self):
        return len(self.v) * DT

    def hold(self, T, blend=0.5):
        n = int(round(T / DT))
        self.v += [0.0] * n
        self.blend += [blend] * n

    def move(self, d, speed, blend=0.5):
        n = max(int(round(abs(d) / speed / DT)), 1)
        self.v += [d / (n * DT)] * n
        self.blend += [blend] * n

    def part(self, kind, t0, **kw):
        self.parts.append(dict(kind=kind, t0=round(t0, 2), t1=round(self.t(), 2), **kw))

    def path(self):
        v = np.array(self.v)
        out = np.zeros_like(v)
        for b in sorted(set(self.blend)):                   # each piece smoothed with its own blend time
            k = int(round(b / DT)) | 1
            w = np.hanning(k + 2)[1:-1]
            w /= w.sum()
            sel = np.array(self.blend) == b
            out += np.convolve(np.where(sel, v, 0.0), w, 'same')
        return np.concatenate([[0.0], np.cumsum(out) * DT])


def ladder(ratio, trans):
    T = Track()
    T.hold(2.0)
    T.move(-AMP, 0.05)
    T.hold(1.0)
    for v in (0.05, 0.003, 0.006, 0.012, 0.025, 0.1, 0.2):
        S = 2 * AMP if v == 0.05 else min(2 * AMP, trans + max(0.04, 2.5 * v))
        t0 = T.t()                                          # each rung starts from the low end
        for i in range(4):
            d = S if i % 2 == 0 else -S
            a = T.t()
            T.move(d, v)
            T.hold(1.5)
            T.part('pass', a, speed=v, direction=int(np.sign(d)), lo=-AMP, hi=-AMP + S)
        T.part('rung', t0, speed=v, stroke=S)
    T.move(AMP, 0.05)
    T.hold(2.0)
    return T


def starts(ratio, trans):
    cnt = 2 * np.pi / 4096 / ratio                          # one motor count, in s
    L = trans + 0.025
    big = 1024 * cnt
    A = max(L, big) + 0.03
    T = Track()
    T.hold(2.0)
    t0 = T.t()
    for d in (A, -2 * A, 2 * A, -2 * A, A - L):
        T.move(d, 0.05)
        T.hold(1.0)
    T.part('range', t0, amp=A, speed=0.05)
    # arrive at -L by a move in the negative direction, so the first start of each block is a turn back
    T.move(0.02, 0.02)
    T.hold(1.0)
    T.move(-0.02, 0.02)
    v = 300 * cnt
    for dwell in (0.5, 2.0, 6.0, 20.0):
        for d, kind in ((L, 'turn'), (L, 'same'), (-L, 'turn'), (-L, 'same')):
            a = T.t()
            T.hold(dwell + 0.3, 0.3)
            b = T.t()
            T.move(d, v, 0.3)
            T.part('start', a, dwell=dwell, after=kind, direction=int(np.sign(d)), go=round(b, 2), speed=v)
    T.hold(1.0, 0.3)
    T.move(L, 0.05)                                         # back to the pose
    T.hold(1.0)

    def loops(counts, cycles, rate):
        a = counts * cnt
        sp = min(rate, 4 * counts / 1.0) * cnt
        t0 = T.t()
        T.move(a, sp, 0.2)
        for _ in range(cycles):
            T.move(-2 * a, sp, 0.2)
            T.move(2 * a, sp, 0.2)
        T.move(-a, sp, 0.2)
        T.part('loops', t0, counts=counts, cycles=cycles, rate=sp / cnt)
    for counts, cycles in ((1024, 2), (512, 2), (256, 3), (128, 3), (64, 4), (128, 2), (256, 2), (512, 1), (1024, 1)):
        loops(counts, cycles, 400)
    T.hold(1.0, 0.2)
    loops(512, 2, 100)
    T.hold(2.0, 0.2)
    return T


# C: the torque the position loop would reach if the motor did not move, over the sliding friction.
# The first, large loop puts the friction in a known state; the last two repeat earlier ones.
SMALL = (3.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.7, 2.3, 3.0, 0.6, 0.15)


def small(ratio, kp, F):
    cnt = 2 * np.pi / 4096 / ratio                          # one motor count, in s
    T = Track()
    T.hold(2.0)
    for level in SMALL:
        a = level * F / kp                                  # travel either side
        sp = a / 1.0                                        # 4 s a loop
        t0 = T.t()
        T.move(a, sp, 0.2)
        for _ in range(3):
            T.move(-2 * a, sp, 0.2)
            T.move(2 * a, sp, 0.2)
        T.move(-a, sp, 0.2)
        T.part('small', t0, level=level, torque=level * F, amp=a, counts=a / cnt, cycles=3)
        T.hold(1.0, 0.2)
    T.hold(1.0)
    return T


def make(path, axis, T, what, TM, kp):
    centre, u, F = EVERY[axis]
    u = np.array(u, float)
    c = np.array(centre[:len(u)])
    s = T.path()
    t = np.arange(len(s)) * DT
    q = c + np.outer(s, u)
    dq = np.gradient(q, DT, axis=0)
    assert abs(s[-1]) < 2e-3, 'does not end at the pose: %g' % s[-1]
    ratio = np.abs(TM @ u).max()
    write(path, t, q, dq, 'the arm alone, %s' % what,
          dict(axis=axis, centre=c.tolist(), direction=u.tolist(), ratio=ratio, kp=kp, trans=0.52 / ratio + 2 * F / kp,
               parts=T.parts), fmt_t='%.2f', fmt_q='%.6f')
    moving = [(j + 1, q[:, j].min(), q[:, j].max()) for j in range(len(u)) if np.ptp(q[:, j]) > 1e-6]
    print('%-14s %4.0f s  %s  peak speed %.2f rad/s, peak acceleration %.2f rad/s^2' % (
        os.path.basename(path), t[-1], '  '.join('J%d %.3f..%.3f' % m for m in moving), np.abs(dq).max(),
        np.abs(np.gradient(dq, DT, axis=0)).max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('axes', nargs='*', choices=list(EVERY) + [[]], default=[])
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--wrist', action='store_true', help='the wrist\'s axes: j5 j6 j7 m5 m6')
    ap.add_argument('--small', action='store_true', help='the C files (small loops) only')
    a = ap.parse_args()
    from wam_sim.arm import Arm
    arm = Arm(a.arm, now=True)
    if a.wrist or set(a.axes) & set(WRIST):
        need_wrist(arm, 'a wrist test (j5 j6 j7 m5 m6)')
    # the position gain the axis is held with (the motor axes: the softer of the differential's two joints)
    kp = {'j%d' % (j + 1): arm.kp[j] for j in range(arm.dof)}
    kp.update(m2=min(arm.kp[1:3]), m3=min(arm.kp[1:3]))
    if arm.dof == 7:
        kp.update(m5=min(arm.kp[4:6]), m6=min(arm.kp[4:6]))
    out = out_dir(a.arm)
    for axis in a.axes or (list(WRIST) if a.wrist else list(AXES)):
        centre, u, F = EVERY[axis]
        TM = arm.j2mp[:len(u), :len(u)]
        ratio = np.abs(TM @ np.array(u, float)).max()
        trans = 0.52 / ratio + 2 * F / kp[axis]             # travel a turn takes: the elements + the controller unwinding
        make(os.path.join(out, 'slow_%s_C.txt' % axis), axis, small(ratio, float(kp[axis]), F),
             '%s loops of %.2f-%.1f N m through the position gain' % (axis, SMALL[1] * F, SMALL[0] * F), TM, float(kp[axis]))
        if a.small:
            continue
        make(os.path.join(out, 'slow_%s_A.txt' % axis), axis, ladder(ratio, trans), '%s speed ladder 3-200 mrad/s' % axis,
             TM, float(kp[axis]))
        make(os.path.join(out, 'slow_%s_B.txt' % axis), axis, starts(ratio, trans),
             '%s starts after stops of 0.5-20 s, then loops of 1024-64 motor counts' % axis, TM, float(kp[axis]))


if __name__ == '__main__':
    main()
