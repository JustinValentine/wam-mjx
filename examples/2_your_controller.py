"""Replace the arm's controller with your own: a soft spring at each joint, pushed by a hand."""
import jax
import jax.numpy as jnp
import numpy as np

from wam_sim import Sim

sim = Sim('wam4')                                            # 4 joints; the same code runs any arm
arm = sim.params()
home = sim.home
stiff = jnp.array([60.0, 60, 40, 40])             # N m/rad
damp = jnp.array([6.0, 6, 3, 3])             # N m s/rad


def cycle(carry, i):
    state, q, dq = carry
    torque = stiff * (home - q) - damp * dq                  # yours; gravity compensation is added for you
    push = jnp.zeros(sim.nv).at[sim.dadr[0]].set(jnp.where((i > 250) & (i < 750), 15.0, 0.0))    # 15 N m on joint 1
    state, log = sim.cycle(arm, state, home, qfrc_ext=push, u_cmd=torque)
    return (state, log['q'], log['dq']), log['q']


_, q = jax.jit(lambda c: jax.lax.scan(cycle, c, jnp.arange(1500)))((sim.init(arm, home), home, jnp.zeros(sim.dof)))
print('joint 1 before, during and after the push, rad:', np.round(np.asarray(q)[[240, 740, 1490], 0], 3))
