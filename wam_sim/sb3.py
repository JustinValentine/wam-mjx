"""An Env for Stable-Baselines3, many arms at once.

    env = VecMonitor(Sb3Env(Env(Reach(), 256)))          # VecMonitor: from stable_baselines3.common.vec_env
    PPO('MlpPolicy', env).learn(1_000_000)
"""
import gymnasium as gym
import jax
import numpy as np
from stable_baselines3.common.vec_env import VecEnv


class Sb3Env(VecEnv):
    def __init__(self, env, seed=0):
        self.env, self.first_seed = env, seed
        super().__init__(env.num_envs, gym.spaces.Box(-np.inf, np.inf, (env.num_obs,), np.float32),
                         gym.spaces.Box(-1.0, 1.0, (env.num_actions,), np.float32))

    def reset(self):
        seed = self._seeds[0] if self._seeds[0] is not None else self.first_seed
        self.first_seed = seed + 1                                # the next reset draws other arms
        self._reset_seeds()
        self.state, obs = self.env.reset(jax.random.PRNGKey(seed))
        return np.array(obs, np.float32)

    def step_async(self, actions):
        self.actions = np.asarray(actions, np.float32)

    def step_wait(self):
        self.state, *out = self.env.step(self.state, self.actions)
        obs, reward, terminated, truncated, last = (np.array(x) for x in out)
        infos = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(terminated | truncated):
            infos[i] = {'terminal_observation': last[i].astype(np.float32), 'TimeLimit.truncated': bool(truncated[i])}
        return obs.astype(np.float32), reward.astype(np.float32), terminated | truncated, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        value = None if attr_name == 'render_mode' else getattr(self.env, attr_name)
        return [value for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError('the arms share one Env; change that instead: .env')

    def env_method(self, method_name, *args, indices=None, **kw):
        return [getattr(self.env, method_name)(*args, **kw) for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]
