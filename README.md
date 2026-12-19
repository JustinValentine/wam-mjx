# wam-mjx

![A simulated WAM swings a pole up from hanging and balances it](media/swingup_strip.png)

A MuJoCo/MJX model of a Barrett WAM identified on the real arm, with everything needed to identify
your own: the program that runs the experiments on the arm, the trajectory files, the fit, and the
checks against held-out data.

The model is more than the MJCF:

- **Links 1-4** come from a fit of the arm's own excitation runs: rigid body, motor rotors and
  viscous friction. The wrist comes from the catalogue values in the arm's configuration.
- **The cable drives' friction** is a bank of Jenkins elements per motor, plus a bank on J2/J3. Each
  element is a spring in series with a slider: after a reversal the friction rises with how far the
  motor has turned, not with how fast. Offsets and the measured cogging come with it.
- **libbarrett's joint position controller** runs at 500 Hz over 2 kHz physics, with encoder
  counts, the velocity filter, PID, torque limits and gravity compensation.
- **An elastic drive** (optional) gives motors 1-4 their own degrees of freedom, on a spring and
  damper per joint.
- **Domain randomization** covers friction, offsets, torque scale, rotors, delay and cogging phase.
  Everything is jit- and vmap-able.

The arm in `arms/slax` is a 7-DOF WAM with a force/torque sensor and a gripper. On its slow
friction tests, which the fit never saw, the closed-loop simulator's commanded torque is within
0.07, 0.35, 0.47, 0.20 N m of the arm's on J1-J4 (median). libbarrett's own model is off by 1.8,
5.3, 2.5, 0.4 N m.

## Example: pole swing-up

<p align="center"><img src="media/swingup.gif" width="420" alt="The simulated arm swings the pole up and balances it"></p>

The arm swings a pole up from hanging and balances it with the wrist's force/torque sensor and its
accelerometer alone: no camera and no sensor on the pole. This is one random elastic arm in the
simulator. It has not run on a real arm yet. The controller and its numbers are in
`examples/balance/README.md`, and `python examples/balance/scripts/render_readme.py` redraws both
pictures.

## Viewer appearance

Run `mjpython scripts/view.py slax` on macOS or `python scripts/view.py slax` on Linux.
Iris is the default with violet links, lilac joints and a gold wrist accent. Try
`--style plain` for the bare model or choose `slate`, `studio`, `lab` or `dark`.
Run `python -m look.palettes` for [four mesh illustrations](look/README.md). Try `--style jade`, `vermilion`, `research` or `porcelain` in the viewer.
The simulation builder stays unchanged. For custom renders wrap its XML in `look.style.restyle(xml)`.

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

The tests and the fit compile two small C++ files with the system's compiler and Eigen (`brew
install eigen`, `apt install libeigen3-dev`).

## Use

Plain MuJoCo, no friction or controller: `models/slax/wam7.xml` (and `wam7_elastic.xml`).
`wam7_friction.xml` adds the cable friction's sliding level as MuJoCo's own dry friction, for use
without the wrapper below. On the slow tests it is within 1.04, 0.32, 0.44, 0.28 N m (a joint at
rest holds anywhere inside its friction, which is J1's 1.04).

```
mjpython scripts/view.py slax                 # the viewer (python on Linux)
python scripts/export_mjcf.py --arm slax      # rewrite models/slax/
```

The closed loop:

```python
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from wam_sim.sim import Sim

sim = Sim('slax')                             # Sim('slax', elastic=True) for the elastic drive
p = sim.params()                              # the nominal arm
q0 = jnp.array([0.0, -1.5, 0.0, 2.0, 0.0, 0.5, 0.0])
refs = jnp.tile(q0, (500, 1)).at[100:, 1].add(0.1)       # 1 s of joint references at 500 Hz
state, log = jax.jit(sim.rollout)(p, sim.init(p, q0), refs)
log['q'], log['tau']                          # joint angles, commanded torque

arms = jax.vmap(lambda k: sim.randomize(k, p))(jax.random.split(jax.random.PRNGKey(0), 64))
```

The randomization ranges (`wam_sim/sim.py`, `RANGES`) are set from slax's data.

## Your own arm

1. Make its folder: `arms/README.md`.
2. Build the program for the arm: `robot/README.md`.
3. Run the experiments and fit: `experiments/README.md`. That covers three 60 s excitation runs
   and the fit, then the slow friction tests and the cogging, the chirps for the drive's
   stiffness, a slow tour of the workspace (standing torque, torque units with a known mass) and
   the wrist's friction.
4. Export the MJCF: `python scripts/export_mjcf.py --arm NAME`.

## Layout

```
wam_sim/       the simulator: MJCF builder, friction, controller, closed loop
arms/          one folder per arm: configuration, fit, values from the experiments
robot/         wam_excitation, the libbarrett program that runs the experiments on the arm
experiments/   trajectory files, the pre-run check, the analyses
ident/         the dynamics fit (cable_ident)
models/        exported MJCF and the meshes
scripts/       viewer, export, replay and scoring against the arm's logs
examples/      pole balancing and swing-up on the arm, with a camera or the force sensor alone
look/          Iris paper renders and MuJoCo viewer styles
tests/         the model against the C++ regressor and friction, the elastic drive, the loop,
               and each experiment's analysis against a simulated arm
```

## Not yet in the model

- **Wrist:** its rotor inertias are placeholders. The wrist experiments have run on slax, but
  `arms/slax/arm.json` does not carry their friction yet. The model takes a friction level for the
  wrist's motors and its differential, not yet the rise after a reversal.
- **Standing torque:** the model carries a constant 0.45 N m on J1 from the slow tests. In the tour
  of 18 Dec, after the cables were tensioned, it was gone, and J2 showed -0.65 N m. `arm.json` still
  has the earlier value.
- **Above about 2 Hz:** the springs in `arm.json` are first estimates. A fit to the chirps of
  18 Dec at two poses gives other values and halves the error from 2 to 4 Hz; it is not in
  `arm.json` yet.
- **Torque units per joint:** J3 and J4 of slax are not settled.
- **Load-dependent stiffness:** the springs are linear, and the 1-5 mm hysteresis is not modelled.

## Licence

BSD 3-Clause (`LICENSE`). The meshes in `models/meshes` are Barrett's, under the GPL
(`models/meshes/COPYING`); the gripper's meshes carry their own licence
(`models/meshes/robotiq_2f140/LICENSE`). The configuration files in `arms/slax/config` and
`config_now` are the arm's libbarrett configuration, and libbarrett is under the GPL.
