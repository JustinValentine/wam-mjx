"""Trained policies, run without PyTorch or a GPU.

    from wam_sim.policy import load, run
    film = run(load('carry_wam7'), goals)       # goals (n, 3): one after another, on a simulated arm
    video('waiter.gif', film['q'], film['sim'], hz=50, points={'#2A9D5B': film['mark']})

policies/ holds the ones that come with the library. save() makes such a file from a training with rsl_rl.
"""
import os

import jax
import jax.numpy as jnp
import numpy as np

from .arm import ROOT

FOLDER = os.path.join(ROOT, 'policies')


def tasks():
    from .env import Reach
    from .tasks import Carry
    return dict(reach=Reach, carry=Carry)


def names():
    return sorted(f[:-4] for f in os.listdir(FOLDER) if f.endswith('.npz'))


class Policy:
    """policy(obs) -> action, both (..., n); works inside jax.jit and vmap. .task and .arm: what it was trained on."""

    def __init__(self, mean, std, layers, task, arm):
        self.mean, self.std, self.layers = jnp.asarray(mean), jnp.asarray(std), [(jnp.asarray(w), jnp.asarray(b)) for w, b in layers]
        self.task, self.arm = task, arm

    def __call__(self, obs):
        x = (obs - self.mean) / (self.std + 0.01)                # as rsl_rl scales it
        for w, b in self.layers[:-1]:
            x = jax.nn.elu(x @ w.T + b)
        w, b = self.layers[-1]
        return x @ w.T + b


def load(name):
    """A name from names(), or a file that save() wrote."""
    file = name if os.path.exists(name) else os.path.join(FOLDER, name + '.npz')
    if not os.path.exists(file):
        raise FileNotFoundError('no policy %r. There are: %s' % (name, ', '.join(names())))
    z = np.load(file)
    n = sum(k.startswith('w') for k in z.files)
    return Policy(z['mean'], z['std'], [(z['w%d' % i], z['b%d' % i]) for i in range(n)], str(z['task']), str(z['arm']))


def save(file, checkpoint, task, arm):
    """checkpoint: the file runner.save() wrote, of a policy like the one in examples/6_train.py (needs PyTorch)."""
    import torch
    d = torch.load(checkpoint, map_location='cpu', weights_only=True)['actor_state_dict']
    a = {k: v.numpy().astype(np.float32) for k, v in d.items()}
    layers = sorted((k[:-7] for k in a if k.startswith('mlp.') and k.endswith('.weight')), key=lambda k: int(k.split('.')[1]))
    np.savez_compressed(file, mean=a['obs_normalizer._mean'][0], std=a['obs_normalizer._std'][0], task=task, arm=arm,
                        **{'w%d' % i: a[k + '.weight'] for i, k in enumerate(layers)},
                        **{'b%d' % i: a[k + '.bias'] for i, k in enumerate(layers)})


def run(policy, goals, seconds=2.5, randomize=False, seed=0):
    """Send the arm to the goals one after another, seconds for each. Returns, with a row for every action (50 a second):
    q (the joints, then the objects), hand, goal, mark (where to draw the goal), and failed; and sim, for figures and videos."""
    from .env import Env
    task = tasks()[policy.task]
    env = Env(task(), 1, arm=policy.arm, randomize=randomize, **getattr(task, 'sim_options', {}))
    goals = np.repeat(np.atleast_2d(np.asarray(goals, np.float32)), round(seconds * task.hz), 0)

    @jax.jit
    def play(key):
        p, s, v = env._new(key)

        def step(c, goal):
            s, v = c
            v = v._replace(goal=goal)
            s, v = env._act(p, s, v, policy(env.task.observe(v)))
            return (s, v), (jnp.concatenate([v.q, v.data.qpos[env.sim.oadr]]), v.hand, env.task.failed(v))
        return jax.lax.scan(step, (s, v), jnp.asarray(goals))[1]
    q, hand, failed = (np.asarray(x) for x in play(jax.random.PRNGKey(seed)))
    return dict(q=q, hand=hand, goal=goals, mark=goals + np.asarray(getattr(task, 'mark', (0, 0, 0))), failed=failed, sim=env.sim)
