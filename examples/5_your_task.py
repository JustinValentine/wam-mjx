"""Your own task, through Gymnasium: reach with joint torques, and get there fast.
Needs: pip install "wam-mjx[gym]" """
import jax.numpy as jnp
import numpy as np

from wam_sim.env import Reach
from wam_sim.gym import WamVecEnv


class TorqueReach(Reach):
    seconds = 1.5
    torque = True

    def command(self, view, action):
        return action * jnp.array([20.0, 20, 10, 10, 2, 2, 0.5])       # N m, on top of gravity compensation

    def reward(self, view):
        return -jnp.linalg.norm(view.goal - view.hand)

    def failed(self, view):
        return jnp.abs(view.dq).max() > 8.0                            # rad/s: out of control


envs = WamVecEnv(TorqueReach(), 32)
obs, _ = envs.reset(seed=0)
total = np.zeros(32)
for _ in range(75):
    action = envs.action_space.sample()                                # your policy goes here
    obs, reward, terminated, truncated, info = envs.step(action)
    total += reward
print('observation', obs.shape, ' mean return of a random policy %.1f' % total.mean())
