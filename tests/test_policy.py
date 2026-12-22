"""The trained policies that come with the library still do their task on the simulated arm."""
import numpy as np
import pytest

from wam_sim import policy


def test_policies_reach_their_goals():
    assert {'reach_slax', 'reach_wam4', 'reach_wam7'} <= set(policy.names())
    film = policy.run(policy.load('reach_wam7'), [[0.5, 0.3, 1.3], [0.6, -0.2, 1.6]], 2.0)
    far = np.linalg.norm(film['hand'] - film['goal'], axis=1)
    assert far[0] > 0.1 and far[99] < 0.015 and far[199] < 0.015
    assert film['q'].shape == (200, 7) and not film['failed'].any()


def test_unknown_policy_names_the_ones_there_are():
    with pytest.raises(FileNotFoundError, match='reach_wam4'):
        policy.load('nothing')
