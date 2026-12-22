"""Send the arm a motion and see what it does.      python examples/1_move.py"""
import jax
import jax.numpy as jnp
import numpy as np

from wam_sim import Sim
from wam_sim.view import video

sim = Sim('slax')                              # or 'wam7', 'wam4', or your own (arms/README.md)
arm = sim.params()

t = jnp.arange(1500) * 0.002                   # 3 s at 500 Hz
refs = jnp.tile(sim.home, (1500, 1))
swing = 1 - jnp.cos(2 * jnp.pi * t / 3)              # 0 to 2 and back
refs = refs.at[:, 0].add(0.4 * swing).at[:, 3].add(-0.3 * swing)      # joints 1 and 4

state, log = jax.jit(sim.rollout)(arm, sim.init(arm, refs[0]), refs)

print('worst tracking error, rad:', np.abs(np.asarray(log['q'] - refs)).max(0).round(3))
print('largest torque, N m:      ', np.abs(np.asarray(log['tau'])).max(0).round(1))
video('move.gif', log, sim)
