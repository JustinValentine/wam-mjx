"""Pictures for a paper. All options: help(wam_sim.view)."""
import jax
import jax.numpy as jnp

from wam_sim import Sim
from wam_sim.view import figure, hand_path, strip, swatches, video

# A task: a table, a cube on it, and two motions to compare.
table = '''<geom type="box" size=".25 .4 .14" pos=".72 0 .78" rgba=".82 .72 .6 1"/>
           <geom type="box" size=".04 .04 .04" pos=".7 .3 .96" rgba=".2 .6 .45 1"/>'''
sim = Sim('slax', build=dict(extra_worldbody=table))           # or 'wam7', 'wam4', or your own arm
arm, run = sim.params(), jax.jit(sim.rollout)
u = jnp.clip(jnp.arange(1000) / 900, 0, 1)[:, None]
u = u * u * (3 - 2 * u)                                        # a smooth start and stop, 2 s
start, end = sim.home.at[0].set(-0.7), sim.home.at[0].set(0.4).at[3].add(-0.3)
_, a = run(arm, sim.init(arm, start), start + u * (end - start))
_, b = run(arm, sim.init(arm, start), start + u * (end - start) - jnp.sin(jnp.pi * u) * jnp.eye(7)[1] * 0.3)

swatches('palettes.png')                                       # pick a palette, or give a colour of your own
figure('reach.png', a, sim, palette='jade')                    # earlier poses faded, and the hand's path
figure('compare.png', a, sim, palette='#0072B2', path=False, view=(150, -25), background=None, shadow=True,
       lines={'#0072B2': hand_path(a, sim), '#D55E00': hand_path(b, sim)})        # two runs, transparent
strip('strip.png', a, sim, n=5, palette='jade', view='left')   # a row of frames
video('reach.gif', a, sim, palette='jade', width=400)          # .mp4 with: pip install "wam-mjx[video]"

# A log from the real arm works the same way (columns t, q1, q2, ...):
# figure('real.png', 'my_log.csv', 'wam7')       or, in a terminal:  wam picture my_log.csv real.png --arm wam7
