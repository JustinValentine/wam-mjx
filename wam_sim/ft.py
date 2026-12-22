"""The wrist's force/torque sensor and its accelerometer as a controller reads them: MuJoCo's exact values
with the real sensor's noise, delay, drift, and the error left after calibration (arms/<name>/ft.json).

    sim = Sim('slax', drive='fitted', build=dict(ft=True))
    p = ft.params(sim.arm);  s = ft.init(p)
    ...  each cycle:  s, y = ft.read(p, s, carry.data.sensordata, key)     # y (9,): N, N m, m/s^2

Hand axes, as the site 'ft'. ft.randomize draws one sensor (vmap over keys for a batch).
"""
import json
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

T = 0.002                         # s, one reading per control cycle
BUF = 4                           # cycles of readings kept for the delay


class Params(NamedTuple):
    sd: jnp.ndarray               # (9,) noise of one reading
    mix: jnp.ndarray              # (3, 3, 3) what force, torque and accelerometer are multiplied by (1 = calibrated)
    bias: jnp.ndarray             # (9,) constant error
    drift: jnp.ndarray            # (3,) force drift, N/s
    delay: jnp.ndarray            # cycles, 0..BUF-1


class State(NamedTuple):
    buf: jnp.ndarray              # (BUF, 9) the newest readings, newest first
    n: jnp.ndarray                # cycles read


def spec(arm):
    f = os.path.join(arm.dir, 'ft.json')
    if not os.path.exists(f):
        raise FileNotFoundError('arms/%s has no ft.json, so no force/torque sensor. Copy arms/slax/ft.json there if '
                                'the arm has one.' % arm.name)
    return json.load(open(f))


def params(arm) -> Params:
    """The calibrated sensor: noise and delay only."""
    v = spec(arm)
    dens = np.concatenate([v['noise_density'][k] for k in ('force', 'torque', 'accel')])
    return Params(sd=jnp.asarray(dens / np.sqrt(2 * T)), mix=jnp.tile(jnp.eye(3), (3, 1, 1)), bias=jnp.zeros(9),
                  drift=jnp.zeros(3), delay=jnp.asarray(v['delay_cycles']))


def init(p: Params) -> State:
    return State(buf=jnp.zeros((BUF, 9)), n=jnp.asarray(0))


def read(p: Params, s: State, sensordata, key):
    """(state, reading (9,)) for this cycle; sensordata as mjcf.build(ft=True) gives it."""
    y = sensordata[:9]
    buf = jnp.where(s.n == 0, jnp.tile(y, (BUF, 1)), jnp.roll(s.buf, 1, axis=0).at[0].set(y))
    y = jnp.einsum('kij,kj->ki', p.mix, buf[p.delay].reshape(3, 3)).reshape(9)
    y = y + p.bias + p.sd * jax.random.normal(key, (9,))
    return State(buf=buf, n=s.n + 1), y.at[:3].add(p.drift * s.n * T)


def randomize(key, p: Params, arm) -> Params:
    """One random sensor around p, within ft.json's ranges."""
    r = spec(arm)['ranges']
    k = jax.random.split(key, 7)

    def mix(kk, scale, tilt):
        a, b = jax.random.split(kk)
        w = jax.random.uniform(a, (3,), minval=-tilt, maxval=tilt)
        W = jnp.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        return jnp.diag(1 + jax.random.uniform(b, (3,), minval=-scale, maxval=scale)) @ (jnp.eye(3) + W)
    u = lambda kk, hi, n: jax.random.uniform(kk, (n,), minval=-hi, maxval=hi)
    mf, ma = mix(k[0], r['force_scale'], r['force_tilt']), mix(k[1], r['accel_scale'], r['accel_tilt'])
    return p._replace(mix=jnp.stack([mf, mf, ma]), sd=p.sd * jax.random.uniform(k[2], (), minval=r['noise'][0], maxval=r['noise'][1]),
                      bias=jnp.concatenate([u(k[3], r['force_bias'], 3), jnp.zeros(3), u(k[4], r['accel_bias'], 3)]),
                      drift=u(k[5], r['force_drift'], 3), delay=jax.random.randint(k[6], (), r['delay_cycles'][0], r['delay_cycles'][1] + 1))
