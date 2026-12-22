"""The RL layer: episodes restart on time, a seed repeats, and Gymnasium accepts it."""
import gymnasium as gym
import jax
import numpy as np
import pytest

import wam_sim.gym
from wam_sim.env import Env, Reach


class Short(Reach):
    seconds = 0.1                 # 5 actions


def test_episodes():
    env = Env(Short(), 4, drive=None)
    runs = []
    for _ in range(2):
        state, obs = env.reset(jax.random.PRNGKey(0))
        ends = []
        for i in range(11):
            state, obs, reward, terminated, truncated, last = env.step(state, np.full((4, 7), 0.5, np.float32))
            ends.append(bool(truncated.all()))
        runs.append(np.asarray(obs))
        assert ends == [i % 5 == 4 for i in range(11)]
        assert np.isfinite(obs).all() and not terminated.any()
    assert np.array_equal(*runs)


def test_gymnasium():
    from gymnasium.utils.env_checker import check_env
    env = gym.make('wam_mjx/Reach-v0', drive=None).unwrapped
    check_env(env, skip_render_check=True)


def test_stable_baselines3():
    pytest.importorskip('stable_baselines3')
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor

    from wam_sim.sb3 import Sb3Env

    class Short(Reach):
        seconds = 0.2                                             # 10 steps
    env = Sb3Env(Env(Short(), 4, arm='wam4', drive=None))
    first = env.reset()
    for k in range(10):
        obs, reward, done, info = env.step(np.zeros((4, 4)))
        assert done.all() == (k == 9)
    assert all(i['TimeLimit.truncated'] and i['terminal_observation'].shape == obs[0].shape for i in info)
    assert np.allclose(obs[:, :4], first[:, :4], atol=1e-3)       # a new episode has begun
    m = PPO('MlpPolicy', VecMonitor(env), n_steps=16, batch_size=32, n_epochs=1, device='cpu').learn(128)
    assert len(m.ep_info_buffer) >= 4 and np.isfinite(m.ep_info_buffer[0]['r'])


def test_carry():
    """The ball starts on the tray of a level hand, and an episode ends when it falls off."""
    from wam_sim.tasks import BALL, Carry
    env = Env(Carry(), 4, arm='wam7', drive=None, randomize=False, **Carry.sim_options)
    state, obs = env.reset(jax.random.PRNGKey(1))
    ball = jax.vmap(env.task.ball)
    at, _, _ = ball(state.view)
    assert np.abs(np.asarray(at[:, :2])).max() < 0.08 and np.allclose(at[:, 2], BALL, atol=2e-3)
    tip = np.zeros((4, 7), np.float32)
    tip[:, 5] = 1.0                                               # bend the wrist and keep it bent
    fell = np.zeros(4, bool)
    for _ in range(60):
        state, obs, reward, terminated, truncated, last = env.step(state, tip)
        fell |= np.asarray(terminated)
    assert fell.all() and np.isfinite(np.asarray(obs)).all()
