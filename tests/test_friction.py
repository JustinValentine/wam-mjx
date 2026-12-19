"""The JAX friction against the C++ model the fit's header is written for
(wam_sim/native/cable_drive_model.h with arms/slax/fit.h), on slow random
J1-J4 paths with many reversals, quantised to encoder counts."""
import os
import subprocess

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)

from wam_sim import friction
from wam_sim.arm import Arm, ROOT, COUNT

NATIVE = os.path.join(ROOT, 'wam_sim', 'native')
BIN = os.path.join(NATIVE, '_friction_ref')
EIGEN = [d for d in ('/usr/include/eigen3', '/usr/local/include/eigen3', '/opt/homebrew/include/eigen3', '/opt/homebrew/include')
         if os.path.isdir(d)]
SRC = r'''
#include <cstdio>
#include "fit.h"
int main() {
    cable_model::Model m(cable_params_slax::params());
    double a, b, c, d;
    cable_model::Vec4 z = cable_model::Vec4::Zero();
    while (std::scanf("%lf %lf %lf %lf", &a, &b, &c, &d) == 4) {
        cable_model::Vec4 q(a, b, c, d);
        m.update(q, z, z);
        const cable_model::Vec4 h = m.hysteresis();
        std::printf("%.17g %.17g %.17g %.17g\n", h[0], h[1], h[2], h[3]);
    }
}
'''


def _reference():
    if not os.path.exists(BIN):
        src = BIN + '.cpp'
        open(src, 'w').write(SRC)
        subprocess.check_call(['c++', '-O2', '-std=c++14', '-I' + NATIVE, '-I' + Arm('slax').dir]
                              + ['-I' + d for d in EIGEN] + ['-o', BIN, src])
    return BIN


def _paths(n=60000, seed=0):
    """Slow random walks about a pose: smoothed noise, so each joint turns back
    every few seconds over a few to a few hundred encoder counts."""
    rng = np.random.default_rng(seed)
    centre = np.array([1.568, -1.45, -1.568, 1.575])
    for scale in (0.002, 0.05):
        v = rng.normal(size=(n, 4))
        k = np.hanning(801)
        v = np.stack([np.convolve(v[:, j], k / k.sum(), 'same') for j in range(4)], 1)
        q = centre + scale * np.cumsum(v, 0) / np.abs(np.cumsum(v, 0)).max(0)
        motor = q @ Arm('slax').TM.T
        yield np.round(motor / COUNT) * COUNT @ np.linalg.inv(Arm('slax').TM).T     # what the encoders give


def test_against_cpp():
    arm = Arm('slax')
    p = friction.params(arm)
    worst = 0.0
    for k, q in enumerate(_paths()):
        out = subprocess.run([_reference()], input='\n'.join('%.17g %.17g %.17g %.17g' % tuple(r) for r in q),
                             capture_output=True, text=True, check=True).stdout
        ref = np.loadtxt(out.splitlines())
        got = np.asarray(friction.replay(p, q))
        err = np.abs(got - ref).max()
        print('path %d: %d samples, friction up to %.2f N m, max |JAX - C++| = %.1e N m' % (k, len(q), np.abs(ref).max(), err))
        worst = max(worst, err)
    assert worst < 1e-9


if __name__ == '__main__':
    test_against_cpp()
