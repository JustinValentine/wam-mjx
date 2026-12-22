"""The fitted drive: it holds still, a random batch stays finite, joint 1 cannot pass its motor's top speed."""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)

from wam_sim.sim import Sim

Q0 = jnp.array([0.2, -1.55, -1.5, 2.0, 0.5, 0.8, -0.5])
SIM = Sim('slax', drive='fitted')
ROLL = jax.jit(SIM.rollout)


def test_hold():
    p = SIM.params()
    end, out = ROLL(p, SIM.init(p, Q0), jnp.tile(Q0, (1000, 1)))
    err = np.abs(np.asarray(out['q'][500:]) - np.asarray(Q0)).max(0)
    assert err[:4].max() < 1e-3 and err[4:].max() < 5e-3
    # the links sag by what the springs carry, which the encoders do not see
    wind = np.asarray(end.data.ten_length)[np.asarray(SIM.eten)]
    sag = np.asarray(out['q'][-1] - out['q_true'][-1])[:4]
    assert np.abs(sag - wind).max() < 2e-4 and np.abs(wind).max() > 2e-3


def test_random_batch():
    p = SIM.params()
    batch = jax.vmap(lambda k: SIM.randomize(k, p))(jax.random.split(jax.random.PRNGKey(1), 8))
    s0 = jax.vmap(lambda pp: SIM.init(pp, Q0))(batch)
    refs = jnp.tile(Q0, (500, 1)).at[100:, 1].add(0.05)
    _, out = jax.jit(jax.vmap(SIM.rollout, in_axes=(0, 0, None)))(batch, s0, refs)
    q = np.asarray(out['q_true'])
    assert np.isfinite(q).all() and np.abs(q[:, -1, 1] - 0.05 + 1.55).max() < 2e-2


def test_top_speed():
    p = SIM.params()
    refs = jnp.tile(Q0, (600, 1)).at[:, 0].add(jnp.clip(jnp.arange(600) * 0.002 * 4.0, 0, 1.5))     # 4 rad/s asked
    top = {}
    for name, pp in (('limited', p), ('free', p._replace(top_speed=None, stall=None))):
        _, out = jax.jit(SIM.rollout)(pp, SIM.init(pp, Q0), refs)
        top[name] = np.abs(np.diff(np.asarray(out['q_true'])[:, 0])).max() / 0.002
    assert top['limited'] < 69.0 / 42.0 * 1.05 and top['free'] > 2.0


def test_stops():
    """Driven 0.15 rad past its stop, joint 1 stays at it, and few solver iterations give what 100 do."""
    p = SIM.params()
    top = float(SIM.model.jnt_range[SIM.model.joint('j1').id][1])
    q0 = Q0.at[0].set(top - 0.4)
    refs = jnp.tile(q0, (500, 1)).at[:, 0].add(jnp.clip(jnp.arange(500) * 0.002, 0, 0.55))
    full = Sim('slax', drive='fitted', iterations=100)
    q = [np.asarray(jax.jit(s.rollout)(p, s.init(p, q0), refs)[1]['q_true']) for s in (SIM, full)]
    assert q[0][:, 0].max() - top < 0.01 and np.abs(q[0] - q[1]).max() < 1e-4
