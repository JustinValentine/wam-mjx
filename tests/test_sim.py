"""The closed loop holds the arm still, and a randomised batch stays finite."""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)

from wam_sim.sim import Sim

POSES = [np.array([1.568, -1.572, -1.568, 1.575, 0, 0, 0.]), np.array([0.2, -1.55, -1.5, 2.0, 0.5, 0.8, -0.5])]


def test_hold():
    sim = Sim()
    p = sim.params()
    roll = jax.jit(sim.rollout)
    for q0 in POSES:
        _, out = roll(p, sim.init(p, jnp.asarray(q0)), jnp.tile(jnp.asarray(q0), (1000, 1)))
        err = np.abs(np.asarray(out['q_true'][500:]) - q0).max(0)
        print('hold: max error mrad', np.round(1e3 * err, 2))
        assert err[:4].max() < 3e-3 and err[4:].max() < 1e-2


def test_random_batch():
    sim = Sim()
    p = sim.params()
    q0 = jnp.asarray(POSES[1])
    batch = jax.vmap(lambda k: sim.randomize(k, p))(jax.random.split(jax.random.PRNGKey(1), 8))
    s0 = jax.vmap(lambda pp: sim.init(pp, q0))(batch)
    refs = jnp.tile(q0, (500, 1)).at[100:, 1].add(0.05)
    _, out = jax.jit(jax.vmap(sim.rollout, in_axes=(0, 0, None)))(batch, s0, refs)
    q = np.asarray(out['q_true'])
    assert np.isfinite(q).all()
    assert np.abs(q[:, -1, 1] - (q0[1] + 0.05)).max() < 5e-3
