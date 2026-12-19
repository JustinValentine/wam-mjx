"""MuJoCo's rigid body against the robot's own regressor.

1. Strict: mj_inverse on the built model equals the regressor on the completed
   parameters (links, rotors, motor viscous) to numerical precision. This checks
   the DH frames, the inertial transforms, gravity and the motor tendons.
2. Against the fit: the same, compared with the fit itself (commanded units).
   This is the completion's residual, the price of real units with the real
   wrist and tool; it must stay below the model's own held-out error (0.17-0.31 N m).
"""
import mujoco
import numpy as np

from wam_sim import complete, mjcf, regressor
from wam_sim.arm import Arm

UNIT = Arm('slax').unit


def _inverse(m, q4, dq4, ddq4):
    d = mujoco.MjData(m)
    out = []
    for q, dq, ddq in zip(q4, dq4, ddq4):
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qacc[:] = 0.0
        d.qpos[:4], d.qvel[:4], d.qacc[:4] = q, dq, ddq
        mujoco.mj_inverse(m, d)
        out.append(d.qfrc_inverse[:4].copy())
    return np.array(out)


def _states(n=400, seed=5):
    q, dq, ddq = complete.states(n, seed)
    q = np.clip(q, complete.RANGES[:4, 0] + 0.05, complete.RANGES[:4, 1] - 0.05)   # off the joint limits
    return q, dq, ddq


def test_strict_rigid_body():
    arm = Arm('slax')
    m = mujoco.MjModel.from_xml_string(mjcf.build(unit=UNIT))
    c = complete.complete('slax', (UNIT,) * 4)
    q, dq, ddq = _states()
    dist = complete.distal(arm, mjcf.tool_body(arm))
    delta = np.concatenate([np.concatenate([mjcf_delta(b) for b in c['links'][:3]]), mjcf_delta(c['links'][3]) + dist])
    expect = regressor.W_rb(q, dq, ddq) @ complete.K_RB @ delta
    expect += (ddq @ arm.TM.T * c['rotor']) @ arm.TM
    expect += (dq @ arm.TM.T * arm.motor_visc / UNIT) @ arm.TM
    got = _inverse(m, q, dq, ddq)
    err = np.abs(got - expect).max()
    print('strict: max |MuJoCo - regressor| = %.2e N m (torques up to %.0f N m)' % (err, np.abs(expect).max()))
    assert err < 1e-6


def mjcf_delta(b):
    return complete.to_delta(b['m'], b['c'], b['I'])


def test_against_fit():
    arm = Arm('slax')
    m = mujoco.MjModel.from_xml_string(mjcf.build(unit=UNIT))
    q, dq, ddq = _states()
    fit = complete.fit_torque(arm, q, dq, ddq) + (dq @ arm.TM.T * arm.motor_visc) @ arm.TM
    got = _inverse(m, q, dq, ddq) * UNIT                       # commanded units
    rms = np.sqrt(((got - fit) ** 2).mean(0))
    print('against the fit: rms %s N m (commanded), of torques rms %s' % (np.round(rms, 3), np.round(np.sqrt((fit ** 2).mean(0)), 1)))
    assert rms.max() < 0.17


if __name__ == '__main__':
    test_strict_rigid_body()
    test_against_fit()
