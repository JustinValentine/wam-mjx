"""The arm as Gymnasium environments.

    env = WamEnv(Reach())                      # one arm
    envs = WamVecEnv(Reach(), 256)             # many, stepped together (gymnasium.vector)
    gymnasium.make('wam_mjx/Reach-v0')         # after: import wam_sim.gym
"""
import gymnasium as gym
import jax
import numpy as np
from gymnasium.vector import AutoresetMode

from .env import Env, Reach


class WamVecEnv(gym.vector.VectorEnv):
    metadata = {'autoreset_mode': AutoresetMode.SAME_STEP}

    def __init__(self, task=None, num_envs=1, **kw):
        self.env, self.num_envs = Env(task or Reach(), num_envs, **kw), num_envs
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (self.env.num_obs,), np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (self.env.num_actions,), np.float32)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, num_envs)
        self.seed = 0

    def reset(self, *, seed=None, options=None):
        self.seed = self.seed + 1 if seed is None else seed
        self.state, obs = self.env.reset(jax.random.PRNGKey(self.seed))
        return np.asarray(obs, np.float32), {}

    def step(self, actions):
        self.state, *out = self.env.step(self.state, np.asarray(actions, np.float32))
        obs, reward, terminated, truncated, last = (np.asarray(x) for x in out)
        done, info = terminated | truncated, {}
        if done.any():
            info = {'final_obs': last.astype(np.float32), '_final_obs': done}
        return obs.astype(np.float32), reward.astype(np.float32), terminated, truncated, info


class WamEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, task=None, **kw):
        self.many = WamVecEnv(task, 1, **kw)
        self.observation_space, self.action_space = self.many.single_observation_space, self.many.single_action_space

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.many.reset(seed=seed)[0][0], {}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.many.step(np.asarray(action)[None])
        return info.get('final_obs', obs)[0], float(reward[0]), bool(terminated[0]), bool(truncated[0]), {}


gym.register('wam_mjx/Reach-v0', entry_point=WamEnv, vector_entry_point=WamVecEnv)
