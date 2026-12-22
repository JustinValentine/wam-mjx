"""Train a policy with PPO, then film it: reach random points, or carry a loose ball on a tray.
Needs: pip install "wam-mjx[rl]"        python examples/6_train.py [--task carry] [--arm wam7] [--iterations 200]"""
import argparse

from wam_sim.rsl import RslEnv                 # first: it leaves room on the GPU for PyTorch
import jax
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from wam_sim.env import Env, Reach
from wam_sim.tasks import Carry
from wam_sim.view import video

ap = argparse.ArgumentParser()
ap.add_argument('--task', default='reach', choices=['reach', 'carry'])
ap.add_argument('--arm', default='slax', help='slax, wam7, wam4 or your own')
ap.add_argument('--copies', type=int, default=4096, help='arms simulated at once')
ap.add_argument('--iterations', type=int, default=200)
ap.add_argument('--rigid', action='store_true', help='the simpler model, 2-3 times as fast (for a laptop)')
args = ap.parse_args()
task = dict(reach=Reach, carry=Carry)[args.task]
options = dict(arm=args.arm, drive=None if args.rigid else 'fitted', **getattr(task, 'sim_options', {}))

net = dict(class_name='MLPModel', hidden_dims=[256, 128], activation='elu', obs_normalization=True)
cfg = dict(num_steps_per_env=24, save_interval=1000, obs_groups=dict(actor=['policy'], critic=['policy']),
           actor=dict(net, distribution_cfg=dict(class_name='GaussianDistribution', init_std=0.6)), critic=net,
           algorithm=dict(class_name='PPO', num_learning_epochs=5, num_mini_batches=4, learning_rate=1e-3,
                          schedule='adaptive', desired_kl=0.01, gamma=0.98, lam=0.95, entropy_coef=0.002))

env = RslEnv(Env(task(), args.copies, **options))
runner = OnPolicyRunner(env, cfg, log_dir='train_out', device=str(env.device))
runner.learn(args.iterations)
runner.save('train_out/policy.pt')

# how close does it get, on arms it has not met
test = RslEnv(Env(task(), 256, **options), seed=1234)
policy, sim, film, goal, dropped = runner.get_inference_policy(), test.env.sim, [], [], 0
for _ in range(test.max_episode_length - 1):
    with torch.inference_mode():
        action = policy(test.get_observations())
    _, _, done, _ = test.step(action.clone())
    dropped += int(done.sum())
    v = test.state.view
    film.append(np.r_[v.q[0], v.data.qpos[0][sim.oadr]])               # one arm, and its objects
    goal.append(np.asarray(v.goal[0]) + getattr(task, 'mark', 0))
far = 1000 * np.linalg.norm(np.asarray(v.goal - v.hand), axis=1)
print('at the end of an episode, 256 new arms: median %.0f mm from the goal, 90 %% within %.0f mm; %d failed'
      % (np.median(far), np.percentile(far, 90), dropped))
video(args.task + '.gif', film, sim, hz=50, points={'#2A9D5B': goal})
