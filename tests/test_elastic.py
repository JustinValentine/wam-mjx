"""The elastic J1-J4 drive: it holds, the links sag by what the springs carry (unseen by the
encoders), an endpoint push gives J K^-1 J^T F, very stiff springs give the rigid arm back,
and a randomised batch stays finite."""
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

jax.config.update('jax_enable_x64', True)

from wam_sim import mjcf
from wam_sim.arm import Arm
from wam_sim.sim import Sim, ELASTIC_RANGES

POSES = [np.array([1.568, -1.572, -1.568, 1.575, 0, 0, 0.]), np.array([0, 0.9, 0, 1.4, 0, 0.3, 0.])]


def test_hold_and_sag():
    sim = Sim(elastic=True)
    p = sim.params()
    roll = jax.jit(sim.rollout)
    for q0 in POSES:
        s0 = sim.init(p, jnp.asarray(q0))
        # the springs carry gravity at the start: K (motor - link) = bias
        bias = np.asarray(s0.data.qfrc_bias)[np.asarray(sim.dadr[:4])]
        defl = np.asarray(sim.motor_q(s0.data) - sim.arm_q(s0.data))[:4]
        assert np.allclose(np.asarray(p.stiffness) * defl, bias, atol=1e-3)
        _, out = roll(p, s0, jnp.tile(jnp.asarray(q0), (1000, 1)))
        enc = np.abs(np.asarray(out['q_motor'][500:]) - q0).max(0)
        drift = np.abs(np.diff(np.asarray(out['q_true'])[[500, -1]], axis=0)).max()
        print('elastic hold: encoder error mrad', np.round(1e3 * enc, 2), 'sag mrad', np.round(1e3 * defl, 2))
        assert enc[:4].max() < 3e-3 and enc[4:].max() < 1e-2 and drift < 1e-3


def test_endpoint_push():
    sim = Sim(elastic=True)
    p = sim.params()
    q0 = POSES[1]
    s0 = sim.init(p, jnp.asarray(q0))
    m, d = sim.model, mujoco.MjData(sim.model)
    sid = m.site('flange').id
    d.qpos[np.asarray(sim.qadr)] = np.asarray(sim.arm_q(s0.data))
    mujoco.mj_forward(m, d)
    J = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, J, None, sid)
    F = np.array([0.0, 0.0, -50.0])
    ext = jnp.asarray(J.T @ F)

    def go(s, a):
        s, log = sim.cycle(p, s, jnp.asarray(q0), ext * a)
        return s, log['q_true'] - log['q_motor']
    scale = jnp.concatenate([jnp.zeros(250), jnp.linspace(0, 1, 250), jnp.ones(500)])
    run = jax.jit(lambda s, sc: jax.lax.scan(go, s, sc)[1])
    # unseen joint deflection from the push: against the same run without it (start-up settling cancels),
    # averaged over the last 0.4 s (J1's link mode rings lightly)
    dq = np.asarray((run(s0, scale) - run(s0, 0.0 * scale))[-200:].mean(0))[:4]
    expect = (J.T @ F)[np.asarray(sim.dadr[:4])] / np.asarray(p.stiffness)
    give = J[:, np.asarray(sim.dadr[:4])] @ dq
    print('push 50 N down: unseen give %.2f mm (springs alone %.2f mm)' % (-1e3 * give[2], -1e3 * (J[:, np.asarray(sim.dadr[:4])] @ expect)[2]))
    assert np.allclose(dq, expect, rtol=0.25, atol=2e-5)


def test_stiff_is_rigid():
    rot = (Arm('slax').motor_rotor,) * 4
    rigid = Sim(xml=mjcf.build(meshes=False, rotor=rot))
    stiff = Sim(xml=mjcf.build(meshes=False, rotor=rot, elastic=True, stiffness=1e5))
    q0 = POSES[1]
    ramp = jnp.asarray(0.5 - 0.5 * np.cos(np.pi * np.clip(np.arange(500) / 250.0, 0, 1)))
    refs = jnp.tile(jnp.asarray(q0), (500, 1)).at[:, 1].add(0.05 * ramp).at[:, 3].add(-0.1 * ramp)
    outs = []
    for sim in (rigid, stiff):
        p = sim.params()
        _, out = jax.jit(sim.rollout)(p, sim.init(p, jnp.asarray(q0)), refs)
        outs.append(out)
    dq = np.abs(np.asarray(outs[0]['q'] - outs[1]['q'])).max(0)
    dtau = np.abs(np.asarray(outs[0]['tau'] - outs[1]['tau'])).max(0)
    print('1e5 N m/rad against rigid: encoders %s mrad, torque %s N m apart' % (np.round(1e3 * dq, 3), np.round(dtau, 2)))
    assert dq.max() < 3e-4


def test_random_batch_elastic():
    sim = Sim(elastic=True)
    p = sim.params()
    q0 = jnp.asarray(POSES[1])
    batch = jax.vmap(lambda k: sim.randomize(k, p))(jax.random.split(jax.random.PRNGKey(1), 8))
    K = np.asarray(batch.stiffness)
    lo, hi = (np.asarray(b) for b in ELASTIC_RANGES['stiffness'])
    assert (K >= lo).all() and (K <= hi).all()
    s0 = jax.vmap(lambda pp: sim.init(pp, q0))(batch)
    refs = jnp.tile(q0, (500, 1)).at[100:, 1].add(0.05)
    _, out = jax.jit(jax.vmap(sim.rollout, in_axes=(0, 0, None)))(batch, s0, refs)
    q = np.asarray(out['q_motor'])
    assert np.isfinite(np.asarray(out['q_true'])).all()
    assert np.abs(q[:, -1, 1] - (q0[1] + 0.05)).max() < 5e-3
