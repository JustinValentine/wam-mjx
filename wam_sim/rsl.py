"""An Env for rsl_rl, the PyTorch PPO that Isaac Lab, mjlab and MuJoCo Playground train with.

    runner = OnPolicyRunner(RslEnv(Env(Reach(), 4096)), cfg, device=...)      # see examples/6_train.py
"""
import os

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')      # leave the GPU's memory to PyTorch as well

import jax
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict


class RslEnv(VecEnv):
    def __init__(self, env, seed=0):
        self.env, self.cfg = env, {}
        self.num_envs, self.num_actions, self.max_episode_length = env.num_envs, env.num_actions, env.steps
        self.state, self.obs = env.reset(jax.random.PRNGKey(seed))
        self.device = self.torch(self.obs).device
        self.episode_length_buf = torch.zeros(env.num_envs, dtype=torch.long, device=self.device)

    @staticmethod
    def torch(x):
        return torch.from_dlpack(x)

    def get_observations(self):
        return TensorDict({'policy': self.torch(self.obs).float()}, batch_size=[self.num_envs], device=self.device)

    def step(self, actions):
        a = jax.dlpack.from_dlpack(actions.detach().contiguous())
        self.state, self.obs, reward, terminated, truncated, _ = self.env.step(self.state, a)
        out = {'time_outs': self.torch(truncated.astype(float).astype('float32'))}
        self.episode_length_buf = self.torch(self.state.step).long()
        done = self.torch((terminated | truncated).astype('int32')).long()
        return self.get_observations(), self.torch(reward).float(), done, out
