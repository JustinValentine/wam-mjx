# wam-mjx

**The Barrett WAM robot arm in MuJoCo and MJX, measured on a real arm.** Train policies on it, learn from
demonstrations, and make the figures for your paper.

![A simulated WAM swings a pole up from hanging and balances it](media/swingup_strip.png)

- **Train.** Thousands of arms at once on one GPU, each a little different. A reaching policy takes 8 minutes.
  Works with Gymnasium, Stable-Baselines3 and rsl_rl.
- **Learn from demonstrations.** Load logs of the arm guided by hand, and write them for LeRobot or robomimic.
- **Make figures and videos.** One call turns a log, simulated or from your own arm, into a picture for a paper.
- **Use your arm.** 4 or 7 joints, with or without the force/torque sensor. A guide measures your own.
- **Close to the real thing.** Cable friction, springs, motor limits, sensor noise and Barrett's joint controller,
  fitted to a real WAM.

## Install

```
pip install "wam-mjx[gym] @ git+https://github.com/JustinValentine/wam-mjx"
```

To run the examples, clone the repository and use `pip install -e ".[gym]"` instead. Linux and macOS, Python 3.10 or
newer. No GPU is needed, except to train on thousands of arms: then also `pip install "jax[cuda12]"`.

## Start here

```python
import jax, jax.numpy as jnp
from wam_sim import Sim

sim = Sim('slax')                                                    # or 'wam7', 'wam4', or your own
arm = sim.params()
refs = jnp.tile(sim.home, (500, 1)).at[100:, 1].add(0.1)             # 1 s of joint positions at 500 Hz
state, log = jax.jit(sim.rollout)(arm, sim.init(arm, refs[0]), refs)
log['q'], log['tau']                                                 # joint angles, commanded torque
```

| Example | |
| --- | --- |
| `examples/1_move.py` | send a motion, save a video |
| `examples/2_your_controller.py` | your own torque controller, and a push on the arm |
| `examples/3_many_arms.py` | 256 arms, each a little different |
| `examples/4_tool_and_sensor.py` | your own tool, and the wrist's force/torque sensor |
| `examples/5_your_task.py` | your own reinforcement learning task, through Gymnasium |
| `examples/6_train.py` | train a policy with PPO and film it. Reaching: 8 minutes on one RTX 4080 SUPER, then within 2 mm of the goal (median, simulated arms it has not met) |
| `examples/7_figure.py` | a figure and a video for a paper |
| `examples/8_demonstrations.py` | learn a motion from demonstrations and give it a new end point |
| `examples/9_trained_policy.py` | film a policy that comes with the library, without a GPU or PyTorch |
| `examples/balance/` | swing a pole up and balance it by force alone |

## Which arm

| Name | |
| --- | --- |
| `slax` | 7 joints, force/torque sensor, gripper. Measured on the real arm |
| `wam7` | 7 joints, no sensor, nothing on the flange. Barrett's standard configuration |
| `wam4` | 4 joints, no sensor, nothing on the flange. Barrett's standard configuration |

`wam7` and `wam4` have not been compared with a real arm. Their masses are Barrett's catalogue values,
their friction and drive are borrowed from slax, and they randomize over wider ranges. To measure your
own WAM and add it to this list, follow `arms/README.md`. Gimbal wrists and 3-joint arms are not supported.

## In your own code

| You use | Take |
| --- | --- |
| MuJoCo | `models/slax/wam7.xml`, `models/wam4/wam4.xml`; `*_friction.xml` adds simple joint friction. Start from the keyframe `home` |
| JAX, MJX | `wam_sim.Sim` |
| Gymnasium | `wam_sim.gym`: `WamEnv`, `WamVecEnv` or `gymnasium.make('wam_mjx/Reach-v0')` |
| Stable-Baselines3 | `wam_sim.sb3.Sb3Env`, many arms at once |
| rsl_rl (Isaac Lab, mjlab and Playground train with it) | `wam_sim.rsl.RslEnv` |
| LeRobot | `wam_sim.demos.lerobot(demos, folder, task)` writes a LeRobotDataset |
| robomimic | `wam_sim.demos.robomimic(demos, file)` writes its HDF5 |
| Movement primitives, your own code | `wam_sim.demos.load(logs, arm)`: arrays of joint angles, velocities and hand poses |

A task is one short class: where the arm starts, what the policy sees, does and is paid for. Copy
`Reach` in `wam_sim/env.py`, or `Carry` in `wam_sim/tasks.py`, which has an object and contact.

## Trained policies

![One task on three arms: a trained policy brings the hand to the green goal](media/policy.png)

`policies/` holds policies trained from scratch in this simulator. They run on a laptop:

```python
from wam_sim.policy import load, run
film = run(load('reach_wam7'), goals)                # one goal after another; film['q'] is ready for a figure
```

| Policy | Distance from the goal, 256 simulated arms it had not met: median, 90 % within |
| --- | --- |
| `reach_slax` | 2 mm, 8 mm |
| `reach_wam7` | 3 mm, 4 mm |
| `reach_wam4` | 3 mm, 11 mm |

None of them has run on a real arm. `examples/6_train.py` trains them, and `wam_sim.policy.save` keeps your own.

## Figures and videos

```python
from wam_sim.view import figure, strip, video
figure('reach.png', log, sim, palette='jade')        # earlier poses faded, and the hand's path
strip('strip.png', log, sim, n=5)                    # a row of frames
video('reach.mp4', log, sim)                         # or .gif
```

<img src="media/reach.png" width="420" alt="The arm at the end of a motion beside a table, earlier poses faded behind it, and the path of its hand">

- **Your data**: a simulator log, an array of joint angles, or a log file from the real arm. In a terminal:
  `wam picture my_log.csv reach.png --arm wam7` (columns `t, q1, q2, ...`).
- **Your scene**: a `Sim`, an arm's name, or your own MuJoCo scene (`'scene.xml'` or an `MjModel`). Objects
  in the scene are drawn too.
- **Your colours**: a palette below, one colour (`palette='#0072B2'`), or parts
  (`palette=dict(shell='white', wrist='black')`).
- **Your page**: `view='front'` or `(azimuth, elevation)`, `width`, `background=None` for a transparent PNG,
  `shadow=True`. `lines={'#D55E00': hand_path(other_log, sim)}` adds the path of another run, `points` adds goals.

<img src="media/palettes.png" width="700" alt="WAM in jade, vermilion, iris, porcelain, graphite and sky"><br>
<img src="media/paper-palettes.png" width="700" alt="WAM in cobalt, mint, fern, saffron, rose and titanium">

For the WAM's grey covers and aluminium links, use [`palette='factory'`](media/factory.png).
[Compare the same reach in the twelve other palettes](look/README.md#choosing-a-palette).
Use `mount=False` for the bare arm or [choose a mount](look/README.md#choosing-a-mount) with
`mount='plate'`, `'disc'` (default), `'pedestal'` or `'barrett'`.

`examples/7_figure.py` shows all of this; `help(wam_sim.view)` lists every option. The renderer is compiled on
first use and needs a C++20 compiler; without one MuJoCo's own is used. `.mp4` needs `pip install "wam-mjx[video]"`.

## Which model

- **`Sim(name, drive='fitted')`** is closest to the arm. Use it for training. J1 of the real arm stops
  accelerating at about 1.6 rad/s; without that limit a policy can learn motions the arm cannot make.
- **`Sim(name)`** has rigid joints and runs 2-3 times as fast.

`sim.randomize(key, arm)` draws a different arm: friction, springs, delay, torque scale. The ranges
come from the real arm's data.

## How close slax is

The model's torque against the real arm's, on runs that were not used for the fit (N m):

| | J1 | J2 | J3 | J4 |
| --- | --- | --- | --- | --- |
| **Moving at up to 1.5 rad/s** (rms, below 10 Hz) | 0.54 | 0.59 | 0.28 | 0.16 |
| libbarrett's own model | 1.89 | 4.89 | 1.42 | 1.49 |
| **Moving slowly** (median error of 12 tests) | 0.21 | 0.38 | 0.46 | 0.19 |
| libbarrett's own model | 1.8 | 5.3 | 2.5 | 0.4 |

libbarrett's model has no friction. The motors' cogging was measured on the slow tests themselves; with it, as in
`Sim('slax')`, J1's 0.21 becomes 0.07. All this is one arm, before its cables were tensioned again.

With `drive='fitted'`, the hand's response to a command is off by a factor of about 1.3 on five pole-balancing runs
kept out of that fit (0.3-20 Hz). With rigid joints it is 1.6.

Known gaps:

- Since the cables were tensioned, J2 is 0.7-1.0 N m off.
- The wrist's rotor inertias are placeholders.
- The motor speed limit was measured on J1 only. Motors 2-4 are assumed to be the same.
- `Sim('slax')` still carries 0.45 N m of standing torque on J1, which was gone after the cables were
  tensioned. The fitted drive leaves it out.
- The torque units of J3 and J4 are not settled.
- The springs are linear, and the 1-5 mm of hysteresis at the hand is not modelled.

More in `arms/slax/README.md`.

## Licence

BSD 3-Clause (`LICENSE`). The meshes in `models/meshes` are Barrett's, under the GPL
(`models/meshes/COPYING`); the gripper's meshes carry their own licence
(`models/meshes/robotiq_2f140/LICENSE`). The configuration files in `arms/slax/config` and
`config_now` are the arm's libbarrett configuration, and libbarrett is under the GPL.
