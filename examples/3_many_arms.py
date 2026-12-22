"""One motion on 256 arms, each with its own friction, delay, springs and torque scale."""
import jax
import jax.numpy as jnp
import numpy as np

from wam_sim import Sim

sim = Sim(drive='fitted')                      # the closest model to the real arm: use it for training
arms = jax.vmap(lambda key: sim.randomize(key, sim.params()))(jax.random.split(jax.random.PRNGKey(0), 256))

home = sim.home
refs = home + jnp.clip(jnp.arange(500) * 0.004, 0, 1)[:, None] * jnp.array([0.6, 0.2, 0, -0.4, 0, 0, 0])[:sim.dof]


def run(arm):
    return sim.rollout(arm, sim.init(arm, home), refs)[1]['q_true'][-1]


q = np.asarray(jax.jit(jax.vmap(run))(arms))
print('where the joints ended, mean:', q.mean(0).round(3))
print('spread between arms, mrad:   ', (1000 * q.std(0)).round(1))
