"""The sensor model: noise at the measured level, the delay, and a random batch."""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)

from wam_sim import ft
from wam_sim.arm import Arm

ARM = Arm('slax')


def run(p, x):
    f = lambda s, a: ft.read(p, s, a[0], a[1])
    return np.asarray(jax.lax.scan(f, ft.init(p), (x, jax.random.split(jax.random.PRNGKey(0), len(x))))[1])


def test_noise():
    p = ft.params(ARM)
    y = run(p, jnp.ones((20000, 9)))
    assert np.allclose(y.mean(0), 1, atol=0.02) and np.allclose(y.std(0), np.asarray(p.sd), rtol=0.05)


def test_delay():
    p = ft.params(ARM)._replace(sd=jnp.zeros(9), delay=jnp.asarray(2))
    x = jnp.arange(10.0)[:, None] * jnp.ones(9)
    assert np.allclose(run(p, x)[3:], np.asarray(x)[1:-2])


def test_random_batch():
    p = ft.params(ARM)
    b = jax.vmap(lambda k: ft.randomize(k, p, ARM))(jax.random.split(jax.random.PRNGKey(2), 16))
    y = jax.vmap(lambda q: ft.read(q, ft.init(q), jnp.ones(9), jax.random.PRNGKey(0))[1])(b)
    assert np.isfinite(np.asarray(y)).all() and np.asarray(b.mix).std() > 0
