"""WAM kinematics in JAX (libbarrett DH) and the pivot's 4-joint IK.

The hand holds the pivot with tool +y (the pole's axis) straight up. J1, J2, J4 and J6
move; J3 = J5 = 0 and J7 = pi/2 (tool +y in the arm's vertical plane, as in the catch
task). With J3 = J5 = 0 the J2, J4 and J6 axes are parallel, so keeping tool y's
horizontal component in that plane at zero keeps it vertical. Task: (pivot x, y, z, tilt).
"""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..')))
from wam_sim.arm import Arm  # noqa: E402

from model import PIVOT_Y, PIVOT_Z  # noqa: E402

ARM = Arm('slax')
ALPHA, A, D = (jnp.asarray(x) for x in (ARM.alpha, ARM.a, ARM.d))
BASE = jnp.array([0.0, 0.0, 1.0])
PIVOT = jnp.array([0.0, PIVOT_Y, PIVOT_Z])
Q7 = np.pi / 2
FREE = jnp.array([0, 1, 3, 5])


def fk(q):
    """q (7,) -> R (3, 3), p (3,) of DH frame 7 in the world."""
    R, p = jnp.eye(3), BASE
    for i in range(7):
        ct, st = jnp.cos(q[i]), jnp.sin(q[i])
        ca, sa = jnp.cos(ALPHA[i]), jnp.sin(ALPHA[i])
        Ri = jnp.array([[ct, -st * ca, st * sa], [st, ct * ca, -ct * sa], [0.0, sa, ca]])
        p = p + R @ jnp.array([A[i] * ct, A[i] * st, D[i]])
        R = R @ Ri
    return R, p


def full(qf):
    return jnp.zeros(7).at[FREE].set(qf).at[6].set(Q7)


def full_rate(qfd):
    """Free-joint velocities or accelerations (4,) -> all 7 (the others still)."""
    return jnp.zeros(7).at[FREE].set(qfd)


def pivot(q):
    R, p = fk(q)
    return p + R @ PIVOT, R[:, 1]


def task(qf):
    q = full(qf)
    c, z = pivot(q)
    h = jnp.array([jnp.cos(q[0]), jnp.sin(q[0]), 0.0])
    return jnp.concatenate([c, (z @ h)[None]])


jac = jax.jacfwd(task)


def ik(target, qf, iters=2):
    """Pivot target (3,), tool z up -> free joints (4,), Newton from qf."""
    goal = jnp.concatenate([target, jnp.zeros(1)])
    for _ in range(iters):
        qf = qf + jnp.linalg.solve(jac(qf), goal - task(qf))
    return qf


def rates(qf, v, a):
    """Free-joint velocity and acceleration for pivot velocity v (3,), acceleration a (3,)."""
    J = jac(qf)
    qd = jnp.linalg.solve(J, jnp.concatenate([v, jnp.zeros(1)]))
    _, Jd = jax.jvp(jac, (qf,), (qd,))
    qdd = jnp.linalg.solve(J, jnp.concatenate([a, jnp.zeros(1)]) - Jd @ qd)
    return qd, qdd


def ik_np(target, qf0, iters=30):
    qf = jnp.asarray(qf0, float)
    for _ in range(iters):
        qf = ik(jnp.asarray(target, float), qf, 1)
    return np.asarray(qf)


# -- fixed yaw (the swing-up): J5 and J7 move too, so the tool keeps one orientation in the world: tool
# +y up and tool z (the gimbal's free axis) along world x, whatever J1 does. With the 4-joint layout the
# tool yaws with J1, and a pole swinging in a fixed plane then twists against the gimbal's stopped axis.
FREE_Y = jnp.array([0, 1, 3, 4, 5, 6])
# the wrist flipped (J5 - pi, -J6, J7 - pi: the same tool rotation): J5's range is -4.76..+1.24, so about -pi it
# has room both ways; about 0 the fixed yaw would run it into +1.24 at about 0.2 m sideways. Flipped, every
# joint stays 0.13 rad inside its range out to 0.3 m sideways over the whole radial range
HOME_GUESS_Y = np.array([0.0, 0.23, 2.10, -np.pi, 0.76, Q7 - np.pi])


def full_y(qf):
    return jnp.zeros(7).at[FREE_Y].set(qf)


def full_rate_y(qfd):
    return jnp.zeros(7).at[FREE_Y].set(qfd)


def task_y(qf):
    R, p = fk(full_y(qf))
    return jnp.concatenate([p + R @ PIVOT, jnp.stack([R[0, 1], R[1, 1], R[1, 2]])])


jac_y = jax.jacfwd(task_y)


def ik_y(target, qf, iters=2):
    goal = jnp.concatenate([target, jnp.zeros(3)])
    for _ in range(iters):
        qf = qf + jnp.linalg.solve(jac_y(qf), goal - task_y(qf))
    return qf


def rates_y(qf, v, a):
    J = jac_y(qf)
    qd = jnp.linalg.solve(J, jnp.concatenate([v, jnp.zeros(3)]))
    _, Jd = jax.jvp(jac_y, (qf,), (qd,))
    qdd = jnp.linalg.solve(J, jnp.concatenate([a, jnp.zeros(3)]) - Jd @ qd)
    return qd, qdd


def ik_np_y(target, qf0, iters=30):
    qf = jnp.asarray(qf0, float)
    for _ in range(iters):
        qf = ik_y(jnp.asarray(target, float), qf, 1)
    return np.asarray(qf)


class Kin:
    """The pivot's IK, 4-joint (tool yaws with J1) or fixed_yaw (6 joints, tool fixed in the world)."""

    def __init__(self, fixed_yaw=False):
        self.fixed_yaw = fixed_yaw
        if fixed_yaw:
            self.full, self.full_rate, self.ik, self.rates, self.guess = full_y, full_rate_y, ik_y, rates_y, HOME_GUESS_Y
            self.task = lambda qf: task_y(qf)[:3]
            self.ik_np = ik_np_y
        else:
            self.full, self.full_rate, self.ik, self.rates = full, full_rate, ik, rates
            self.task = lambda qf: task(qf)[:3]
            self.ik_np = ik_np
            self.guess = np.array([0.0, 0.23, 2.10, -0.76])
