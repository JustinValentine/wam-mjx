"""Watch a trained policy, on any computer.        python examples/9_trained_policy.py [reach_slax]"""
import sys

import numpy as np

from wam_sim.policy import load, names, run
from wam_sim.view import figure, video

name = sys.argv[1] if len(sys.argv) > 1 else 'reach_wam7'
print('policies:', ', '.join(names()))
policy = load(name)                                            # or your own: wam_sim.policy.save() makes the file
if policy.task == 'carry':                                     # inside the region it was trained on: an arc
    a, r = np.array([0.7, -0.8, 0.3, -0.5]), np.array([0.48, 0.54, 0.46, 0.52])
    goals = np.c_[r * np.cos(a), r * np.sin(a), [1.67, 1.62, 1.64, 1.68]]
else:
    goals = np.array([[0.45, 0.33, 1.3], [0.6, -0.3, 1.5], [0.4, -0.2, 1.25], [0.6, 0.25, 1.6]])
film = run(policy, goals)
last = np.arange(1, len(goals) + 1) * len(film['q']) // len(goals) - 1
print('distance to each goal when its time is up (mm):', (1000 * np.linalg.norm(film['hand'] - film['goal'], axis=1))[last].round(1))

video(name + '.gif', film['q'], film['sim'], hz=50, points={'#2A9D5B': film['mark']}, palette='cobalt', width=440)
leg = slice(last[0], last[1] + 1)                              # the second leg as a picture
figure(name + '.png', film['q'][leg], film['sim'], points={'#2A9D5B': film['mark'][last[1]]}, palette='cobalt')
