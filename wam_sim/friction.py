"""The cable drive's friction as forces on the simulated arm: the fit's Jenkins
(Maxwell-slip) elements in motor coordinates and on the J2/J3 joint side, and
the per-joint offsets. (The motor viscous term is a tendon damping in the MJCF.)

One element is a spring of slip displacement delta in series with a Coulomb
slider of force w: its state z is clamped to [-delta, delta] after each
position increment, and it pushes back with w z / delta. Driven by position
increments, it is the same in a forward simulation as in the controller's
estimate (cable_drive_model.h), and it does not depend on the step size.

Everything here is pure JAX, so it runs under jit, vmap and MJX; the state is
a small pytree carried with the simulation state. Torques are in commanded
units, as fitted; the simulator divides them by the torque unit.
"""
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .arm import Arm


class Params(NamedTuple):
    TM: jnp.ndarray           # (4, 4) motor angle = TM q
    motor_slip: jnp.ndarray   # (K,) motor rad
    motor_w: jnp.ndarray      # (4, K) N m at the motor (commanded)
    joint_slip: jnp.ndarray   # (K,) joint rad
    joint_w: jnp.ndarray      # (2, K) N m at J2, J3 (commanded)
    offset: jnp.ndarray       # (4,) N m at the joints (commanded)
    cog: jnp.ndarray          # (4, 2H) motor torque repeating with motor angle: cos/sin of 1..H per turn (commanded)


class State(NamedTuple):
    zm: jnp.ndarray           # (4, K) element deflections, motor rad
    zj: jnp.ndarray           # (2, K) element deflections, joint rad
    q_prev: jnp.ndarray       # (4,) J1-J4 at the last update


def cogging(arm: Arm):
    """The arm's measured cogging: harmonics 1-12 of one motor turn per motor (experiments/cogging.py),
    in motor angle as zeroed when measured (a new zero calibration may shift their phase). Zero
    if the arm has none."""
    import json
    if not arm.cogging_file or not os.path.exists(arm.cogging_file):
        return np.zeros((4, 24))
    h = json.load(open(arm.cogging_file))
    return np.array([h.get(str(m), [0.0] * 24) for m in range(4)])


def params(arm: Arm, scale=None) -> Params:
    """scale: optional multipliers {'motor_w': (4,), 'joint_w': (2,), 'offset': (4,), 'slip': float}
    for domain randomisation (all 1 = the fit), 'offset_add': (4,) N m added to the offsets,
    'cog': scale of the measured cogging (default 0 = off; 1 = as measured)."""
    s = scale or {}
    return Params(TM=jnp.asarray(arm.TM),
                  motor_slip=jnp.asarray(arm.motor_slip) * s.get('slip', 1.0),
                  motor_w=jnp.asarray(arm.motor_w) * jnp.asarray(s.get('motor_w', np.ones(4)))[:, None],
                  joint_slip=jnp.asarray(arm.joint_slip) * s.get('slip', 1.0),
                  joint_w=jnp.asarray(arm.joint_w) * jnp.asarray(s.get('joint_w', np.ones(2)))[:, None],
                  offset=jnp.asarray(arm.offset) * jnp.asarray(s.get('offset', np.ones(4)))
                  + jnp.asarray(s.get('offset_add', np.zeros(4))),
                  cog=jnp.asarray(cogging(arm)) * s.get('cog', 0.0))


def init(p: Params, q4) -> State:
    K = p.motor_slip.shape[0]
    return State(zm=jnp.zeros((4, K)), zj=jnp.zeros((2, K)), q_prev=jnp.asarray(q4))


def update(p: Params, s: State, q4):
    """Move the elements by the increment to q4; return the new state and the friction
    torque the elements now hold (J1-J4, commanded units; the arm feels minus this)."""
    dq = q4 - s.q_prev
    dx = p.TM @ dq
    zm = jnp.clip(s.zm + dx[:, None], -p.motor_slip[None, :], p.motor_slip[None, :])
    zj = jnp.clip(s.zj + dq[1:3, None], -p.joint_slip[None, :], p.joint_slip[None, :])
    fm = jnp.sum(p.motor_w * zm / p.motor_slip[None, :], axis=1)
    fj = jnp.sum(p.joint_w * zj / p.joint_slip[None, :], axis=1)
    tau = p.TM.T @ fm + jnp.concatenate([jnp.zeros(1), fj, jnp.zeros(1)])
    return State(zm=zm, zj=zj, q_prev=q4), tau


def update_split(p: Params, s: State, qm4, dq_link):
    """update() for an elastic drive: the motor elements move with the motors (qm4: motor angles
    as joint angles, TM^-1 x), the J2/J3 bank with the links (dq_link: their increment, J1-J4).
    Returns the new state and the torques now held (commanded, joint coordinates): (motor side,
    including the cogging at the motor angles, J2/J3 bank)."""
    dx = p.TM @ (qm4 - s.q_prev)
    zm = jnp.clip(s.zm + dx[:, None], -p.motor_slip[None, :], p.motor_slip[None, :])
    zj = jnp.clip(s.zj + dq_link[1:3, None], -p.joint_slip[None, :], p.joint_slip[None, :])
    s = State(zm=zm, zj=zj, q_prev=qm4)
    return s, torque_split(p, s)


def torque_split(p: Params, s: State):
    """torque() as (motor side with cogging, J2/J3 bank), joint coordinates, commanded units."""
    fm = jnp.sum(p.motor_w * s.zm / p.motor_slip[None, :], axis=1)
    fj = jnp.sum(p.joint_w * s.zj / p.joint_slip[None, :], axis=1)
    return p.TM.T @ fm + cog_torque(p, s.q_prev), jnp.concatenate([jnp.zeros(1), fj, jnp.zeros(1)])


def cog_torque(p: Params, q4):
    """Joint torque of the motors' cogging at q4 (commanded units)."""
    x = p.TM @ q4
    H = p.cog.shape[1] // 2
    k = jnp.arange(1, H + 1)
    basis = jnp.stack([jnp.cos(k[None, :] * x[:, None]), jnp.sin(k[None, :] * x[:, None])], axis=2).reshape(4, 2 * H)
    return p.TM.T @ jnp.sum(p.cog * basis, axis=1)


def shift_cog(cog, phi):
    """The cogging harmonics (4, 2H) with each motor's angle shifted by phi (4,) rad."""
    H = cog.shape[1] // 2
    k = jnp.arange(1, H + 1)
    a, b = cog[:, 0::2], cog[:, 1::2]
    c, s = jnp.cos(k[None, :] * phi[:, None]), jnp.sin(k[None, :] * phi[:, None])
    return jnp.stack([a * c + b * s, -a * s + b * c], axis=2).reshape(cog.shape)


def torque(p: Params, s: State):
    """The torque the elements hold in state s, plus the cogging at its angles (commanded
    units), without moving them."""
    fm = jnp.sum(p.motor_w * s.zm / p.motor_slip[None, :], axis=1)
    fj = jnp.sum(p.joint_w * s.zj / p.joint_slip[None, :], axis=1)
    return p.TM.T @ fm + jnp.concatenate([jnp.zeros(1), fj, jnp.zeros(1)]) + cog_torque(p, s.q_prev)


@jax.jit
def replay(p: Params, q):
    """Run the elements along a joint path q (n, 4) from rest at q[0]: (n, 4) friction torques."""
    def step(s, qk):
        s, tau = update(p, s, qk)
        return s, tau
    _, taus = jax.lax.scan(step, init(p, q[0]), q)
    return taus


def hold_state(p: Params, q4, tau_f):
    """Element states holding the friction torque tau_f (J1-J4, commanded) at q4, as if the
    arm had come to q4 by one straight move from rest (the virgin curve). Joints whose
    torque is beyond what the elements can hold are left at the band's edge. numpy, for
    initialising a replay from a logged standstill."""
    from scipy.optimize import least_squares
    TM = np.asarray(p.TM)
    ds, dj = np.asarray(p.motor_slip), np.asarray(p.joint_slip)
    wm, wj = np.asarray(p.motor_w), np.asarray(p.joint_w)

    def states(dq):
        zm = np.clip((TM @ dq)[:, None], -ds[None, :], ds[None, :])
        zj = np.clip(dq[1:3, None], -dj[None, :], dj[None, :])
        return zm, zj

    def held(dq):
        zm, zj = states(dq)
        fm = (wm * zm / ds).sum(1)
        fj = (wj * zj / dj).sum(1)
        return TM.T @ fm + np.r_[0.0, fj, 0.0]

    r = least_squares(lambda x: held(x) - np.asarray(tau_f), np.zeros(4), x_scale=1e-3)
    zm, zj = states(r.x)
    return State(zm=jnp.asarray(zm), zj=jnp.asarray(zj), q_prev=jnp.asarray(q4)), held(r.x)
