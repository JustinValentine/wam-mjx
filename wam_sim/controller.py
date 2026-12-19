"""libbarrett's joint position control as it runs on the arm, in JAX:
motor encoders (4096 counts a motor turn, so joint angles are quantised through
j2mp), the velocity estimate (backward difference, then joint_velocity_filter),
the PID (derivative of the error, sample to sample, as libbarrett's
PIDController), the control signal limit, and the calibrated gravity
compensation (gravitycal mus, g = 9.805). Output: commanded torque, commanded
units, every 2 ms.
"""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .arm import Arm, COUNT, T_CTRL


class Params(NamedTuple):
    j2mp: jnp.ndarray
    mp2j: jnp.ndarray
    kp: jnp.ndarray
    kd: jnp.ndarray
    ki: jnp.ndarray
    u_limit: jnp.ndarray
    omega_v: jnp.ndarray
    alpha: jnp.ndarray        # DH, for the gravity model
    theta: jnp.ndarray
    mu: jnp.ndarray           # (7, 3) gravitycal
    g: jnp.ndarray            # (3,) world gravity of the controller's model
    count_phase: jnp.ndarray  # (7,) where the encoder grid sits, in counts (0 = at the zero)


class State(NamedTuple):
    e_prev: jnp.ndarray
    i_err: jnp.ndarray
    q_prev: jnp.ndarray       # last measured joint angles
    v: jnp.ndarray            # filtered joint velocity (what libbarrett reports)
    started: jnp.ndarray


def params(arm: Arm, count_phase=None) -> Params:
    grav = arm.gravity
    return Params(j2mp=jnp.asarray(arm.j2mp), mp2j=jnp.asarray(np.linalg.inv(arm.j2mp)),
                  kp=jnp.asarray(arm.kp), kd=jnp.asarray(arm.kd), ki=jnp.asarray(arm.ki),
                  u_limit=jnp.asarray(arm.u_limit), omega_v=jnp.asarray(arm.omega_v),
                  alpha=jnp.asarray(grav.alpha), theta=jnp.asarray(grav.theta), mu=jnp.asarray(grav.mu),
                  g=jnp.asarray(grav.G_WORLD),
                  count_phase=jnp.zeros(arm.dof) if count_phase is None else jnp.asarray(count_phase))


def init(dof=7) -> State:
    z = jnp.zeros(dof)
    return State(e_prev=z, i_err=z, q_prev=z, v=z, started=jnp.array(False))


def measure(p: Params, q):
    """Joint angles as the encoders report them."""
    x = p.j2mp @ q / COUNT - p.count_phase
    return p.mp2j @ ((jnp.round(x) + p.count_phase) * COUNT)


def _rot(theta, alpha):
    ct, st, ca, sa = jnp.cos(theta), jnp.sin(theta), jnp.cos(alpha), jnp.sin(alpha)
    return jnp.array([[ct, -st * ca, st * sa], [st, ct * ca, -ct * sa], [0.0, sa, ca]])


def gravity(p: Params, q):
    """libbarrett's calibrated gravity torque (cable_ident.config.Gravity, cdlbt/calgrav.c)."""
    n = q.shape[0]
    Rp = [_rot(q[j] + p.theta[j], p.alpha[j]) for j in range(n)]
    Rw, R = [], jnp.eye(3)
    for j in range(n):
        R = R @ Rp[j]
        Rw.append(R)
    tau = []
    t_next = None
    for j in range(n - 1, -1, -1):
        g = Rw[j].T @ p.g
        t = jnp.cross(g, p.mu[j])
        if t_next is not None:
            t = t + Rp[j + 1] @ t_next
        tau.append((Rp[j] @ t)[2])
        t_next = t
    return jnp.stack(tau[::-1])


def step(p: Params, s: State, q_true, ref, u_cmd=None):
    """One 2 ms cycle: (new state, commanded torque, measured q, reported velocity).
    u_cmd (7,): a joint torque commanded in place of the position loop's (gravity compensation stays on, the
    same limit applies), as when a torque source feeds libbarrett's joint-torque sum; ref is then unused
    but for the loop's memory."""
    qm = measure(p, q_true)
    q_prev = jnp.where(s.started, s.q_prev, qm)
    raw_v = (qm - q_prev) / T_CTRL
    a = 1.0 / (1.0 + p.omega_v * T_CTRL)                         # FirstOrderFilter, backward Euler
    v = a * s.v + (1.0 - a) * raw_v
    e = ref - qm
    e_prev = jnp.where(s.started, s.e_prev, e)
    i_err = s.i_err + p.ki * T_CTRL * e
    u = p.kp * e + i_err + p.kd * (e - e_prev) / T_CTRL
    if u_cmd is not None:
        u = u_cmd
    u = jnp.clip(u, -p.u_limit, p.u_limit)
    tau = u + gravity(p, qm)
    return State(e_prev=e, i_err=i_err, q_prev=qm, v=v, started=jnp.array(True)), tau, qm, v
