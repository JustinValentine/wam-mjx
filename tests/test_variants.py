"""The other WAMs: 4 joints, and 7 without a sensor. Each holds still, moves, and stands randomizing."""
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

jax.config.update('jax_enable_x64', True)

from wam_sim import controller, ft, mjcf
from wam_sim.arm import Arm
from wam_sim.sim import Sim


@pytest.mark.parametrize('name, dof', [('wam4', 4), ('wam7', 7)])
def test_moves(name, dof):
    sim = Sim(name, drive='fitted')
    p = sim.params()
    refs = jnp.tile(sim.home, (400, 1)).at[100:, 1].add(0.05)
    batch = jax.vmap(lambda k: sim.randomize(k, p))(jax.random.split(jax.random.PRNGKey(0), 4))
    q = np.asarray(jax.jit(jax.vmap(lambda a: sim.rollout(a, sim.init(a, sim.home), refs)[1]['q']))(batch))
    assert q.shape == (4, 400, dof) and np.abs(q[:, -1] - np.asarray(refs[-1])).max() < 5e-3


@pytest.mark.parametrize('name', ['wam4', 'wam7'])
def test_gravity(name):
    """Barrett's own gravity calibration holds the model up: masses, lengths and signs agree."""
    arm = Arm(name)
    m = mujoco.MjModel.from_xml_string(mjcf.build(name, meshes=False))
    d, p = mujoco.MjData(m), controller.params(arm)
    err = []
    for q in np.random.default_rng(0).uniform(arm.ranges[:, 0], arm.ranges[:, 1], (50, arm.dof)):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        err.append(np.asarray(controller.gravity(p, q)) - d.qfrc_bias)
    assert np.sqrt(np.mean(np.square(err), 0)).max() < 1.5


def test_no_sensor():
    with pytest.raises(FileNotFoundError, match='no force/torque sensor'):
        ft.params(Arm('wam4'))
