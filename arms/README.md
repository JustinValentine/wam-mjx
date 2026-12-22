# Your own arm

One folder per arm. This page takes a WAM from nothing to a simulator that matches it: 4 joints, or 7
with the wrist, with or without the force/torque sensor. Gimbals and 3-DOF arms are not supported.

`wam status myarm` shows at any time what is known, what is done, and the exact next command. All
commands run in the repository's top folder.

**On your computer** (Python 3.10 or newer):

```
git clone https://github.com/JustinValentine/wam-mjx && cd wam-mjx
pip install -e ".[fit]"
wam new myarm --config /etc/barrett
```

`--config` is the folder the arm runs with, `~/.barrett` or `/etc/barrett` on its computer. If that is
another computer, copy the folder over first. Add `--sensor` if the arm has the force/torque sensor, and
`--tool 0.9 0 0 0.05` if something is on the flange (kg, then its centre of mass in m from the middle of
the flange, z out).

**On the arm's computer**: clone the repository, build `robot/wam_excitation` (`robot/README.md`), and copy
`arms/myarm` there. It needs no Python.

| step | command | at the arm | gives |
| --- | --- | --- | --- |
| 1 | `robot/build/wam_excitation arms/myarm/logs/myarm_excite_1.dat`, then `_2`, `_3` | 10 min | |
| 2 | `wam fit myarm` | | links, rotors, friction, an estimate of the torque unit |
| 3 | `python experiments/make_session.py --arm myarm`, then the `check.py` line it prints | | |
| 4 | `robot/run_session.sh myarm` | 2 h (4 joints), 3.5 h (7) | |
| 5 | `python experiments/analyse_session.py --arm myarm --write` | | offsets, cogging, springs, wrist friction |
| 6 | the tour with a known mass (`experiments/README.md`) | 10 min | the torque unit |

**Steps 1 and 2 are the minimum.** After them `Sim('myarm')` has your arm's links and friction. Until
then it uses Barrett's catalogue and slax's friction. Steps 3 to 6 make it better, and can be spread over
days: the session is in blocks, the useful ones first, and a block that has run is skipped.

With two computers, copy `experiments/out/myarm` to the arm's before step 4, and `arms/myarm/logs` back
after steps 1, 4 and 6.

To see what the arm did in a log:
`wam picture arms/myarm/logs/myarm_excite_1.dat excite.gif --arm myarm --to 10` (or a `.png`).

Keep the E-stop in hand and the space clear for every run. Play only files that `check.py` calls ok.

## Where everything is

```
arms/myarm/
  arm.json             every value below
  config/              the arm's libbarrett configuration, as it was for the fit
  config_now/          the same today, if it changed since (wam config myarm --config /etc/barrett)
  tool.conf            what is on the flange
  logs/                the arm's logs (not in git)
  fit.json, fit.h      written by wam fit; links.json is the simulator's copy of the links
  cog_harmonics.json   written by fit_cogging.py
  ft.json              the sensor's noise and delay (slax's, until you measure yours)
  old/                 what was replaced: every change keeps the file before it
experiments/out/myarm/ the files the arm plays, and the simulator's runs of them
```

Set `WAM_SIM_ARMS` to keep the arms' folders elsewhere.

## Every value in arm.json

Change one with `wam set myarm KEY VALUE`, for example `wam set myarm offset_add 0.2 0 0 0`. Go back to
the default with `wam set myarm offset_add --default`. The file can also be edited by hand.

| key | what it is | unit | where it comes from |
| --- | --- | --- | --- |
| `description` | one line about the arm | | you |
| `config`, `group` | libbarrett's configuration and the arm's group in it (`wam4`, `wam7w`): kinematics, catalogue links, gains, limits, gravity calibration, motor ratios | | `wam new`. To change a gain, change it on the arm, then `wam config` |
| `config_now` | the configuration of today, if it changed after the fit. The experiment files and `check.py` use it; the model keeps `config` | | `wam config` |
| `sensor` | whether the arm has the force/torque sensor | yes, no | `wam new --sensor` |
| `tool` | what is on the flange: mass and centre of mass | kg, m | weigh it. `wam set myarm tool 0.9 0 0 0.05` |
| `fit`, `excitation` | links 1-4, rotors, friction and offsets, and the logs they come from | | `wam fit` |
| `torque_unit` | commanded torque over real torque, one number for the arm (default 1; slax 0.8) | | step 6. `wam fit` estimates it from the catalogue's weight |
| `joint_gain` | each joint's delivered torque relative to `torque_unit` (default 1) | | step 6 prints each joint's unit; you decide |
| `offset_add` | standing torque added to the fit's offsets, J1-J4 (default 0) | N m | `analyse_tour.py` |
| `base_tilt` | gravity's sideways part, for a base that is not level (default level) | m/s^2 | `analyse_tour.py` prints it; you decide |
| `cogging`, `cogging_scale` | the torque that repeats with motor angle, and how much of it to use (default off). A new zero calibration shifts it: repeat the ladders | 0 to 1 | `fit_cogging.py` |
| `stiffness` | the cable drive's springs, J1-J4, for the elastic model | N m/rad | `analyse_chirp.py`, or `analyse_link.py` with the sensor |
| `damping_ratio` | their damping, one number or four | 1 = critical | the same |
| `wrist_friction` | friction of motors 5-7 and of the J5/J6 differential | N m, N m s/rad | `analyse_wrist.py` |
| `motor_rotor` | rotor inertia of motors 1-4, for the elastic model (default 9.29e-5) | kg m^2 | the motors' data |
| `wrist_rotor` | rotor inertia of motors 5-7 (default 1e-5, a guess) | kg m^2 | the motors' data; no script here measures it |
| `borrow` | the arm whose friction and drive stand in for what is not measured yet | | `wam new` writes slax |
| `drive` | a complete drive in one file, in place of the borrowed one (only slax has one) | | not made by a script here |
| `ranges` | how far `randomize()` varies this arm, in place of the usual ranges (names in `wam_sim/sim.py`) | | `wam new` makes them wide; the analyses narrow them |
| `sources` | which script, log and day each value came from | | written with the value |
