"""Demonstrations: resampling, trimming, and the files learning libraries read."""
import numpy as np
import pytest

from wam_sim import HOME
from wam_sim.arm import Arm
from wam_sim.demos import load

T = np.arange(0, 4, 0.002)
S = np.clip((T - 1) / 2, 0, 1)                                    # still for 1 s, moves for 2 s, still for 1 s
Q = np.array(HOME) + (S * S * (3 - 2 * S))[:, None] * [0.8, 0.2, 0, -0.5, 0, 0.3, 0]


def test_load(tmp_path):
    noise = np.random.default_rng(0).normal(0, 5e-4, Q.shape)
    np.savetxt(tmp_path / 'a.csv', np.column_stack([T + 7, Q + noise]), delimiter=',')
    a, b = load([str(tmp_path / 'a.csv'), Q], 'wam7')
    for e in (a, b):
        assert 1.9 < e['t'][-1] < 2.3                             # the still parts are gone
        assert np.allclose(np.diff(e['t']), 0.02)
        assert np.allclose(e['action'][:-1], e['q'][1:])
        assert e['hand'].shape == (len(e['t']), 7) and np.allclose(np.linalg.norm(e['hand'][:, 3:], axis=1), 1)
    whole = load(Q, 'wam7', trim=0)[0]
    assert np.abs(whole['q'] - np.stack([np.interp(whole['t'], T, x) for x in Q.T], 1)).max() < 1e-3
    assert np.abs(whole['dq'][100, 0] - np.gradient(Q[:, 0], 0.002)[1000]) < 0.01
    with pytest.raises(ValueError, match='4 joints|has 4'):
        load(Q, 'wam4')
    with pytest.raises(ValueError, match='does not move'):
        load(Q[:200], 'wam7')


def test_robomimic(tmp_path):
    h5py = pytest.importorskip('h5py')
    from wam_sim.demos import robomimic
    demos = load([Q, Q[::-1]], 'wam7')
    robomimic(demos, str(tmp_path / 'd.hdf5'), 'wam7')
    with h5py.File(tmp_path / 'd.hdf5') as f:
        g = f['data/demo_1']
        a = g['actions'][()]
        assert np.abs(a).max() <= 1 and g.attrs['num_samples'] == len(a) == len(g['obs/q'])
        lo, hi = f['data'].attrs['low'], f['data'].attrs['high']
        assert np.allclose(lo + (a + 1) / 2 * (hi - lo), demos[1]['action'], atol=1e-5)      # back to radians
        assert np.allclose(g['next_obs/q'][:-1], g['obs/q'][1:])
        assert np.allclose(np.stack([lo, hi], 1), Arm('wam7').ranges)
