"""Demonstrations for learning from demonstration: from logs of the arm to what learning libraries read.

    demos = load(['pour_1.csv', 'pour_2.csv'], 'wam7')            # guided by hand, teleoperated or simulated
    lerobot(demos, 'data/pour', task='pour the cup')              # a LeRobotDataset (ACT, diffusion policies, ...)
    robomimic(demos, 'data/pour.hdf5')                            # robomimic's HDF5
    log = play(demos[0], sim)                                     # does the (simulated) arm follow it?

A demonstration is a dict of arrays with a row per step: t (s), q and dq (n, joints), hand (n, 7: position in m
and quaternion w x y z), and action (n, joints): the joint position to be at one step later.
Camera pictures: demo['images'] = {'front': (n, height, width, 3) uint8}, one per step of demo['t'].
"""
import json
import os

import mujoco
import numpy as np

from . import mjcf
from .arm import Arm
from .view import load as read


def load(logs, arm='slax', hz=50, log_hz=500, trim=0.02):
    """Demonstrations at hz steps a second. logs: files with columns t, q1, q2, ... (see wam_sim.view.load), simulator logs,
    or arrays (n, joints) at log_hz. trim: cut the time before the first and after the last motion, rad/s (0: keep all)."""
    if isinstance(logs, (str, os.PathLike, dict)) or getattr(logs, 'ndim', 0) == 2:
        logs = [logs]
    m = mujoco.MjModel.from_xml_string(mjcf.build(arm, meshes=False))
    d, site, n, out = mujoco.MjData(m), m.site('flange').id, Arm(arm).dof, []
    for x in logs:
        t, q = read(os.fspath(x)) if isinstance(x, (str, os.PathLike)) else (x.get('t'), x['q']) if isinstance(x, dict) else (None, x)
        q = np.asarray(q, float)
        if q.ndim != 2 or q.shape[1] != n:
            raise ValueError('a demonstration has the shape %s; %s has %d joints' % (q.shape, arm, n))
        t = np.arange(len(q)) / log_hz if t is None else np.asarray(t, float) - t[0]
        area = np.vstack([np.zeros(n), np.cumsum((q[1:] + q[:-1]) / 2 * np.diff(t)[:, None], 0)])      # the mean over each step
        at, w = np.arange(0, t[-1], 1 / hz), 0.5 / hz
        a, b = np.maximum(at - w, 0), np.minimum(at + w, t[-1])
        whole = lambda s: np.stack([np.interp(s, t, area[:, k]) for k in range(n)], 1)
        q = (whole(b) - whole(a)) / (b - a)[:, None]
        dq = np.gradient(q, 1 / hz, axis=0)
        if trim:
            k, i = max(round(0.1 * hz), 1), np.arange(len(q))     # the speed over 0.2 s, so that noise is not motion
            before, after = np.maximum(i - k, 0), np.minimum(i + k, len(q) - 1)
            moving = np.flatnonzero(np.abs(q[after] - q[before]).max(1) * hz > trim * (after - before))
            if not len(moving):
                raise ValueError('the arm does not move in %s' % (x if isinstance(x, (str, os.PathLike)) else 'this demonstration'))
            keep = slice(moving[0], moving[-1] + 1)
            at, q, dq = at[keep] - at[keep][0], q[keep], dq[keep]
        hand = np.zeros((len(q), 7))
        for i in range(len(q)):
            d.qpos[:n] = q[i]
            mujoco.mj_kinematics(m, d)
            hand[i, :3] = d.site_xpos[site]
            mujoco.mju_mat2Quat(hand[i, 3:], d.site_xmat[site])
            if i and hand[i, 3:] @ hand[i - 1, 3:] < 0:
                hand[i, 3:] *= -1                                 # the same rotation, without a jump
        out.append(dict(t=at, q=q, dq=dq, hand=hand, action=np.vstack([q[1:], q[-1:]])))
    return out


def play(demo, sim, params=None):
    """Have the simulated arm follow a demonstration (its t and q); the simulator's log. log['q_true'] is where it went."""
    import jax
    import jax.numpy as jnp
    p = sim.params() if params is None else params
    s = np.arange(0, demo['t'][-1], 0.002)
    refs = jnp.asarray(np.stack([np.interp(s, demo['t'], x) for x in np.asarray(demo['q']).T], 1))
    return jax.jit(sim.rollout)(p, sim.init(p, refs[0]), refs)[1]


def _rate(demos):
    return round(1 / np.median(np.diff(demos[0]['t'])))


def lerobot(demos, folder, task, state=('q',), repo_id=None, robot='barrett_wam'):
    """Write a LeRobotDataset (pip install "lerobot[dataset]"). state: what goes into observation.state, e.g. ('q', 'dq', 'hand')."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    parts = dict(q='q', dq='dq', hand='hand')
    row = lambda e: np.concatenate([np.asarray(e[k]) for k in state], 1).astype(np.float32)
    names = [parts.get(k, k) + str(i + 1) for k in state for i in range(np.shape(demos[0][k])[1])]
    n = demos[0]['action'].shape[1]
    features = {'observation.state': dict(dtype='float32', shape=(len(names),), names=names),
                'action': dict(dtype='float32', shape=(n,), names=['q%d' % (i + 1) for i in range(n)])}
    for k, x in demos[0].get('images', {}).items():
        features['observation.images.' + k] = dict(dtype='video', shape=np.shape(x)[1:], names=['height', 'width', 'channels'])
    ds = LeRobotDataset.create(repo_id or 'local/' + os.path.basename(os.path.normpath(folder)), fps=_rate(demos), features=features,
                               root=folder, robot_type=robot)
    for e in demos:
        s = row(e)
        for i in range(len(s)):
            ds.add_frame({'observation.state': s[i], 'action': e['action'][i].astype(np.float32), 'task': task,
                          **{'observation.images.' + k: x[i] for k, x in e.get('images', {}).items()}})
        ds.save_episode()
    ds.finalize()
    print('wrote %s: %d demonstrations, %d steps' % (folder, len(demos), sum(len(e['t']) for e in demos)))


def robomimic(demos, file, arm='slax'):
    """Write robomimic's HDF5 (pip install h5py). robomimic wants actions in -1..1: they are joint positions
    scaled by the arm's range, action = 2 (q - low) / (high - low) - 1; low and high are in the file (data.attrs)."""
    import h5py
    lo, hi = Arm(arm).ranges.T
    if os.path.dirname(file):
        os.makedirs(os.path.dirname(file), exist_ok=True)
    with h5py.File(file, 'w') as f:
        data = f.create_group('data')
        data.attrs['total'] = sum(len(e['t']) for e in demos)
        data.attrs['env_args'] = json.dumps(dict(env_name='wam', type=2, env_kwargs=dict(arm=arm, hz=_rate(demos))))
        data.attrs['low'], data.attrs['high'] = lo, hi
        for i, e in enumerate(demos):
            g, n = data.create_group('demo_%d' % i), len(e['t'])
            g.attrs['num_samples'] = n
            g['actions'] = np.clip(2 * (e['action'] - lo) / (hi - lo) - 1, -1, 1).astype(np.float32)
            g['rewards'] = np.r_[np.zeros(n - 1), 1.0].astype(np.float32)
            g['dones'] = np.r_[np.zeros(n - 1), 1].astype(np.int64)
            obs = dict(q=e['q'], dq=e['dq'], hand_pos=e['hand'][:, :3], hand_quat=e['hand'][:, 3:], **{k + '_image': v for k, v in e.get('images', {}).items()})
            for k, x in obs.items():
                x = np.asarray(x) if k.endswith('_image') else np.asarray(x, np.float32)
                g['obs/' + k], g['next_obs/' + k] = x, np.concatenate([x[1:], x[-1:]])
    print('wrote %s: %d demonstrations' % (file, len(demos)))
