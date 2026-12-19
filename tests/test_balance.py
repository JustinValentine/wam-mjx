"""The balance example's control law, without running the arm."""
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'examples', 'balance'))

import balance  # noqa: E402
import model  # noqa: E402


def gain(cfg, le, f):
    """Hand acceleration per rad of tilt error at f Hz, with the LQR's own loop closed."""
    K, A, B = balance.lqr_design(cfg, le)
    assert np.abs(np.linalg.eigvals(A - B @ K[None])).max() < 1
    z = np.exp(2j * np.pi * f * balance.T)
    return abs(np.linalg.solve(z * np.eye(len(K)) - A + B @ K[None], -B * K[0])[4, 0])


def test_band_limited_law_rolls_off():
    """With the jerk as a state the command falls off twice as steeply above the loop's bandwidth."""
    le = model.pole_params(length=0.6, top=0.5, tube=0.08, marker=0.0)['le']
    plain, band = balance.force_swingup(), balance.band_limited()
    assert len(balance.lqr_design(plain, le)[0]) == 5 and len(balance.lqr_design(band, le)[0]) == 6
    assert 0.7 < gain(band, le, 1.0) / gain(plain, le, 1.0) < 1.5
    assert gain(band, le, 8.0) < 0.4 * gain(plain, le, 8.0)
    assert gain(band, le, 24.0) < 0.15 * gain(plain, le, 24.0)
    slope = lambda c: np.log2(gain(c, le, 24.0) / gain(c, le, 12.0))
    assert -1.2 < slope(plain) < -0.8 and slope(band) < -1.7
