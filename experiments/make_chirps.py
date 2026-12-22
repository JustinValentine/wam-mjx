"""Chirps for the drive's stiffness and damping (J1-J4), and for the wrist (J5-J7).

    python experiments/make_chirps.py [--arm slax] [--level 0.8]

writes into experiments/out/<arm>/, each with a .json beside it:
  chirp_j<k>_<level>.txt     J1-J4, one joint: a position chirp 0.7 -> 30 Hz in 80 s about the test
                             pose, t q1-q4 dq1-dq4 at 500 Hz. Its amplitude follows the torque the
                             position loop will ask for, so the commanded torque stays near one
                             level over the sweep (lo, mid, hi: LEVEL below).
  chirp_up_j<k>_<level>.txt  the same about a second pose (upper arm vertical, forearm level), at
                             two levels well above the friction. There the J2/J3 motors carry
                             little standing load, so J2 and J3 can be driven hard, and the links'
                             inertia couples the joints differently: one set of drive springs has
                             to explain both poses.
  chirp_up_m2.txt, _m3.txt   J2 and J3 together so that only motor 2 or motor 3 turns (the
                             differential's two cable runs, one at a time).
  wrist_chirp_j<k>.txt       J5-J7, one joint: a chirp 0.7 -> 30 Hz (rotor inertia, drive).
                             t q1-q7 dq1-dq7; only made for a 7-DOF arm.
All of these have run on slax (experiments/README.md).

Why: above about 2 Hz the motors move with a fraction of the rigid model's torque, and slow data
cannot say where the drive gives. A chirp with a known reference gives each joint's response from
torque to encoder, 1-30 Hz, from the motor side alone (analyse_chirp.py). On slax the low levels
turned out to be ruled by friction (the motors move a few encoder counts and stall near 3-5 Hz), so
a level has to be several times the sliding friction to show the drive.

The amplitudes use the arm's gains of today (arm.json "config_now" if it has one). J2 carries the reaction
of every chirp on top of gravity, so all levels are scaled down if its torque limit is under 28 N m
(Barrett's own is 20; slax's is 80). J2's own level is at most 0.3 of it: at Barrett's gains the J2 loop
resonates near 5 Hz on an elastic drive, and the torque doubles there. Check every file with check.py
before it goes to the arm: it simulates the run and flags a motor torque the J2/J3 motors cannot give.
--level 0.8 makes them all weaker, if it does.
"""
import argparse
import os

import mujoco
import numpy as np

from common import POSE, POSE_J2, out_dir, write

DT = 0.002
# The second pose: upper arm vertical, forearm level. Close to the centre of the built-in excitation.
POSE_UP = np.array([0.0, 0.0, 0.0, 1.57, 0.0, 0.0, 0.0])
CENTRE = {1: POSE, 2: POSE_J2, 3: POSE, 4: POSE, 5: POSE, 6: POSE, 7: POSE}
F0, F1, T_SWEEP, T_HOLD = 0.7, 30.0, 80.0, 5.0
# Commanded-torque amplitude each sweep aims at, N m. Sliding friction on slax is about 1.7 2.6 1.8 1.0
# on J1-J4. At the test pose motor 3 holds 0.7 N m against gravity and gives no more than 1.39: a J2
# chirp at 12 N m stopped it there, the controller wound up and the safety board cut the motors. So
# no J2 or J3 'hi' at that pose; the second pose has them.
LEVEL = {'lo': {1: 3.0, 2: 4.0, 3: 3.0, 4: 1.5}, 'mid': {2: 7.0}, 'hi': {1: 8.0, 4: 4.0},
         'wrist': {5: 0.6, 6: 0.6, 7: 0.3}}
LEVEL_UP = {'mid': {1: 5.0, 2: 7.0, 3: 5.0, 4: 2.5}, 'hi': {1: 10.0, 2: 13.0, 3: 9.0, 4: 4.0}}
J2_LIMIT, J2_SHARE = 28.0, 0.3                             # N m; J2's own level, of its limit
# One motor of the J2/J3 differential: (direction in J1-J4, torque along it in N m). Along these a unit
# of travel turns the motor 28.25 rad, as J2 alone would turn each of the two.
K23 = 28.25 / 16.8155
MOTOR = {'m2': ([0, 0.5, -0.5 * K23, 0], 5.0), 'm3': ([0, 0.5, 0.5 * K23, 0], 5.0)}
A_MAX = {1: 0.04, 2: 0.04, 3: 0.04, 4: 0.04, 5: 0.15, 6: 0.15, 7: 0.15}     # rad
V_MAX = {1: 0.8, 2: 0.8, 3: 0.8, 4: 0.8, 5: 1.5, 6: 1.5, 7: 1.5}           # rad/s (the program refuses 1.0, wrist 2.0)


def inertia_matrix(sim, q):
    """J1-J4's inertia matrix at the pose (links and rotors), real units."""
    m = sim.model
    d = mujoco.MjData(m)
    d.qpos[np.asarray(sim.qadr)] = q[:sim.arm.dof]
    mujoco.mj_forward(m, d)
    dof = np.asarray(sim.dadr)[:4]
    M = np.zeros((4, 4))
    for i in range(4):
        e, out = np.zeros(m.nv), np.zeros(m.nv)
        e[dof[i]] = 1.0
        mujoco.mj_mulM(m, d, out, e)
        M[:, i] = out[dof]
    return M


def amplitude_along(f, u, level, arm, M, unit):
    """Amplitude of travel (rad along direction u of J1-J4) at frequency f for a commanded torque
    of about `level` along u: rigid links under the four PD loops."""
    u = np.asarray(u, float)
    T = np.zeros(len(f))
    for i, w in enumerate(2 * np.pi * f):
        C = np.diag(arm.kp[:4] + 1j * w * arm.kd[:4])
        q = np.linalg.solve(-w ** 2 * unit[:4, None] * M + C, C @ u)
        T[i] = np.abs(u @ (C @ (u - q)))
    big = np.abs(u).max()                                 # the joint that moves most keeps the joints' limits
    return np.minimum(np.minimum(level / T, A_MAX[1] / big), V_MAX[1] / big / (2 * np.pi * f))


def inertia(sim, q, j):
    """The joint's own inertia at the pose (links and rotors), real units."""
    m = sim.model
    d = mujoco.MjData(m)
    d.qpos[np.asarray(sim.qadr)] = q[:sim.arm.dof]
    mujoco.mj_forward(m, d)
    a = int(np.asarray(sim.dadr)[j - 1])
    e, out = np.zeros(m.nv), np.zeros(m.nv)
    e[a] = 1.0
    mujoco.mj_mulM(m, d, out, e)
    return out[a]


def amplitude(f, j, level, arm, I, unit):
    """Reference amplitude (rad) at frequency f for a commanded torque of about `level`: the
    torque a rigid joint of inertia I under the PD loop asks for per rad of reference."""
    w = 2 * np.pi * f
    C = arm.kp[j - 1] + 1j * w * arm.kd[j - 1]
    P = -1.0 / (unit * I * w ** 2)                       # commanded torque -> rad
    T = np.abs(C / (1 + C * P))
    return np.minimum(np.minimum(level / T, A_MAX[j]), V_MAX[j] / w)


def chirp(j, level, arm, I, unit, along=None):
    """(t, offset of joint j, its rate, info): hold, exponential sweep F0 -> F1, hold.
    along=(u, M): travel along direction u of J1-J4 instead (I is not used)."""
    n0, n1 = int(T_HOLD / DT), int(T_SWEEP / DT)
    ts = np.arange(n1) * DT
    k = np.log(F1 / F0) / T_SWEEP
    f = F0 * np.exp(k * ts)
    phase = 2 * np.pi * F0 * (np.exp(k * ts) - 1) / k
    A = amplitude(f, j, level, arm, I, unit) if along is None else amplitude_along(f, along[0], level, arm, along[1], unit)
    fade = np.minimum(1.0, np.minimum(ts, T_SWEEP - ts) / 2.0)
    fade = 0.5 - 0.5 * np.cos(np.pi * fade)
    x = A * fade * np.sin(phase)
    x = np.concatenate([np.zeros(n0), x, np.zeros(n0)])
    t = np.arange(len(x)) * DT
    return t, x, np.gradient(x, DT), dict(f0=F0, f1=F1, t0=T_HOLD, t1=T_HOLD + T_SWEEP, rate=k)


def one_joint(centre, j, t, x, dx, n):
    q = np.tile(centre[:n], (len(t), 1))
    dq = np.zeros_like(q)
    q[:, j - 1] += x
    dq[:, j - 1] = dx
    return q, dq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--level', type=float, default=1.0, help='scale every torque level, at most 1 (default 1)')
    a = ap.parse_args()
    if not 0 < a.level <= 1:
        ap.error('--level is between 0 and 1')
    from wam_sim.sim import Sim, unit_joints
    sim = Sim(a.arm, now=True)
    arm = sim.arm
    unit = unit_joints(arm)
    out = out_dir(a.arm)
    made = []

    def of(level, j):
        """The torque level for joint j on this arm."""
        level *= min(1.0, arm.u_limit[1] / J2_LIMIT)
        return a.level * (min(level, J2_SHARE * arm.u_limit[1]) if j == 2 else level)

    def joint_chirp(name, j, level, centre, n, what):
        I = inertia(sim, centre, j)
        t, x, dx, info = chirp(j, level, arm, I, unit[j - 1])
        q, dq = one_joint(centre, j, t, x, dx, n)
        meta = dict(joint=j, kind='chirp', level=level, centre=centre.tolist(), inertia=I,
                    peak_rad=float(np.abs(x).max()), peak_speed=float(np.abs(dx).max()), duration=float(t[-1]), **info)
        write(os.path.join(out, name), t, q, dq, 'the arm alone, J%d chirp %.1f-%.0f Hz%s' % (j, F0, F1, what), meta)
        made.append((name, meta))

    for j in (1, 2, 3, 4):
        for lv in ('lo', 'mid', 'hi'):
            if j in LEVEL[lv]:
                joint_chirp('chirp_j%d_%s.txt' % (j, lv), j, of(LEVEL[lv][j], j), CENTRE[j], 4, ', about %.1f N m' % of(LEVEL[lv][j], j))
        for lv in ('mid', 'hi'):
            joint_chirp('chirp_up_j%d_%s.txt' % (j, lv), j, of(LEVEL_UP[lv][j], j), POSE_UP, 4,
                        ', about %.1f N m, upper arm vertical' % of(LEVEL_UP[lv][j], j))
    M = inertia_matrix(sim, POSE_UP)
    for axis, (u, level) in MOTOR.items():
        u, level = np.array(u, float), min(of(level, 2), of(level, 3))
        t, s, ds, info = chirp(0, level, arm, None, unit, along=(u, M))
        q = POSE_UP[:4] + np.outer(s, u)
        dq = np.outer(ds, u)
        j = int(np.argmax(np.abs(u))) + 1                    # the joint that moves most: what the analyses follow
        meta = dict(joint=j, axis=axis, direction=u.tolist(), kind='chirp', level=level, centre=POSE_UP.tolist(),
                    inertia=float(u @ M @ u / (u @ u)), peak_rad=float(np.abs(q - POSE_UP[:4]).max()),
                    peak_speed=float(np.abs(dq).max()), duration=float(t[-1]), **info)
        write(os.path.join(out, 'chirp_up_%s.txt' % axis), t, q, dq,
              'the arm alone, motor %s chirp %.1f-%.0f Hz, about %.1f N m, upper arm vertical' % (axis[1], F0, F1, level), meta)
        made.append(('chirp_up_%s.txt' % axis, meta))
    if arm.dof == 7:
        for j in (5, 6, 7):
            I = inertia(sim, CENTRE[j], j)
            t, x, dx, extra = chirp(j, of(LEVEL['wrist'][j], j), arm, I, unit[j - 1])
            q, dq = one_joint(CENTRE[j], j, t, x, dx, 7)
            name = 'wrist_chirp_j%d.txt' % j
            meta = dict(joint=j, kind='chirp', centre=CENTRE[j].tolist(), inertia=I, peak_rad=float(np.abs(x).max()),
                        peak_speed=float(np.abs(dx).max()), duration=float(t[-1]), **extra)
            write(os.path.join(out, name), t, q, dq, 'the arm alone, J%d chirp' % j, meta)
            made.append((name, meta))
    for name, m in made:
        print('%-22s %5.0f s  peak %.4f rad, %.2f rad/s  (joint inertia %.3f kg m^2)' % (
            name, m['duration'], m['peak_rad'], m['peak_speed'], m['inertia']))


if __name__ == '__main__':
    main()
