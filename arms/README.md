# arms

One folder per arm. The simulator, the fit and the experiment scripts all take the folder's name
(`--arm NAME`, `Sim('NAME')`, `mjcf.build('NAME')`). Set `WAM_SIM_ARMS` to keep the folders
elsewhere.

```
arms/NAME/
  arm.json             what the arm is and the values the fit does not give
  config/              the arm's libbarrett configuration, as on its computer when it was fitted
  config_now/          the same today, if the gains or the calibration have changed since (optional)
  logs/                the arm's logs (not in git)
  fit.json, fit.h      written by the fit (ident/)
  cog_harmonics.json   written by experiments/fit_cogging.py
```

## arm.json

| key | |
| --- | --- |
| `config`, `group` | the libbarrett configuration and the arm's group in it (`wam7w`, ...): kinematics, catalogue inertias, gains, torque limits, motor-to-joint matrix |
| `config_now` | optional: the configuration of today. The experiment generators and `check.py` take the controller (gains, limits, gravity calibration) from it; the model and its replays keep `config` |
| `tool` | the tool's mass and centre of mass, in the format of libbarrett's tool files |
| `fit` | the dynamics fit, `fit.json` |
| `excitation` | the excitation logs the fit reads, relative to the folder |
| `torque_unit` | commanded torque over real torque, one number for the arm |
| `joint_gain` | per joint, the delivered torque relative to `torque_unit` (default 1) |
| `offset_add` | N m added to the fit's J1-J4 offsets (default 0) |
| `cogging`, `cogging_scale` | the cogging harmonics and how much of them to apply (default 0: off) |
| `motor_rotor` | J1-J4 rotor inertia at the motor, kg m^2, for the elastic drive |
| `wrist_rotor` | J5-J7 rotor inertia at the motor, kg m^2 |
| `stiffness`, `damping_ratio` | the elastic drive's spring per joint (N m/rad, J1-J4) and its damping ratio |
| `base_tilt` | gravity's horizontal part in the base frame, m/s^2, for a base that is not level (default: level; from the tour) |
| `wrist_friction` | `coulomb` and `viscous` for motors 5-7 and `joint` for the joint side of the J5/J6 differential (default: none; from `analyse_wrist.py`) |

## A new arm

1. Copy `slax/` to `arms/NAME/`. Replace `config/` with the arm's own files from its computer
   (`/etc/barrett` or `~/.barrett`: `default.conf` or the arm's own `.conf`, the `wam*.conf` and
   `calibration_data/`). Set `config` and `group`. Write the arm's tool file and set `tool`.
2. Delete `fit.json`, `fit.h` and `cog_harmonics.json`, and remove `cogging` from arm.json, so
   nothing of slax's is left.
3. Start `torque_unit` at 1 and the other values at their defaults. Then follow
   `experiments/README.md`: excitation runs, the fit, then the slow tests, the chirps and the
   tour for the rest.

The simulator models 7-DOF WAMs: links 1-4 come from the fit, the wrist from the configuration's
catalogue values. The robot program and the fit also work on a 4-DOF arm.
