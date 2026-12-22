"""Learning from demonstration: load demonstrations, save them for a learning library, learn one as a movement
primitive, and let the simulated arm perform it with a new end point.
Needs: pip install "wam-mjx[demos]" """
import numpy as np
from movement_primitives.dmp import DMP

from wam_sim import HOME, Sim
from wam_sim.demos import load, play, robomimic
from wam_sim.view import figure, hand_path

# Yours, guided by hand on the real arm:   demos = load(['pour_1.csv', 'pour_2.csv'], 'wam7')     columns t, q1, ...
t = np.linspace(0, 1, 1500)[:, None]                            # here: three made-up ones, 3 s each
ease, lift = t * t * (3 - 2 * t), np.sin(np.pi * t)
rng = np.random.default_rng(0)
demos = load([np.array(HOME) + ease * [1.0, 0.3, 0, -0.4, 0, 0.3, 0] + lift * [0, -0.4, 0, 0.3, 0, 0, 0] * rng.uniform(0.8, 1.2, 7)
              for _ in range(3)], 'wam7')

robomimic(demos, 'demos.hdf5', 'wam7')
# from wam_sim.demos import lerobot;  lerobot(demos, 'my_dataset', task='reach over')      (pip install "lerobot[dataset]")

first = demos[0]
dmp = DMP(n_dims=7, execution_time=first['t'][-1], dt=0.02, n_weights_per_dim=30)
dmp.imitate(first['t'], first['q'])
goal = first['q'][-1] + [0.3, 0.1, 0, 0.2, 0, 0, 0]
dmp.configure(goal_y=goal)
new = dict(zip('tq', dmp.open_loop()))

sim = Sim('wam7')
log = play(new, sim)
print('end point missed by %.1f mrad (worst joint)' % (1e3 * np.abs(log['q_true'][-1] - goal).max()))
figure('dmp.png', log, sim, palette='sky', path=False,          # orange: the demonstration; blue: the new motion
       lines={'#D55E00': hand_path(first['q'], sim), '#0072B2': hand_path(log, sim)})
