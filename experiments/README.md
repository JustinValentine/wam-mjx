# experiments: what each run on the arm is for

`arms/README.md` has the steps in order, and `wam status myarm` prints the next command. This page says
what each run measures and why, and how to run one file alone. Files and simulated runs go to
`experiments/out/<arm>/`, the arm's logs to `arms/<arm>/logs/`. Every script takes `--arm` and `--help`.
All commands run in the repository's top folder.

On the arm, keep the E-stop in hand and the space clear. The program stops a run when a joint leaves its
bounds or lags the reference by 0.1 rad. It does not check the J2/J3 motors' torque, which is why
`check.py` exists: every file must say ok there first.

The files follow the arm's configuration. A 4-DOF arm gets J1-J4 only. An arm without the force/torque
sensor is never run with `--ft`, and its springs come from the motors' side alone.

## Excitation: links, rotors, friction

Three runs of 60 s, J1-J4. The program moves the arm to the start itself and holds the wrist at zero.
`wam fit myarm` fits them (`ident/README.md`). On slax the fit left 0.52, 0.59, 0.28, 0.20 N m rms on
J1-J4 below 10 Hz.

To see how good the model is on a run it has not seen, record a fourth as
`arms/myarm/logs/myarm_excite_check.dat`: `wam fit` scores it and does not fit it. For more data than the
built-in run, `python -m cable_ident design --arm myarm --out excite2.txt` (in `ident/`) makes a further one.

## The session

`make_session.py` makes the files for the arm and joins them into blocks, the ones that give a value
first. `robot/run_session.sh` plays them in one run of the program: Shift-Activate, Enter, and Shift-Idle
after the last block. A block that has its log is skipped, so after a stop the same command carries on.
To leave a block out, remove its line in `experiments/out/myarm/session.list`.

| block | min | what it gives |
| --- | --- | --- |
| `session_1_tour` | 8 (17) | `offset_add` |
| `session_8_ladders` | 29 | `cogging` |
| `session_3_chirps_up` | 16 | `stiffness`, `damping_ratio` |
| `session_5_wrist_joints` | (21) | `wrist_friction`, together with 6 |
| `session_6_wrist_motors` | (25) | |
| `session_2_chirps` | 11 (16) | nothing: shows how good the model is at a second pose |
| `session_4_small` | 20 | nothing: the friction before it slides |
| `session_7_wrist_starts` | (28) | nothing: the wrist's starts and reversals |
| `session_9_starts` | 34 | nothing: J1-J4's starts and reversals |

In brackets: 7 joints. `analyse_session.py --arm myarm --write` cuts the logs, runs the analyses and puts
the values into arm.json; `--checks` also runs the comparisons that give no value. Once arm.json has
`cogging`, a new session leaves out blocks 8 and 9.

### The slow tour

The slow tests sit at one pose. The tour follows the excitation's path through the whole workspace at a
twelfth of its speed, there and back. The mean of the two directions is the standing torque with no
friction in it; half their difference is the friction alone. The analysis fits the standing torque's error
as a scale on each joint's gravity torque, an offset per joint and a tilt of the base, and shows what is
left. `--write` adds the mean error of each joint to `offset_add`.

### Speed ladders, starts and small loops (`slow_*`)

One axis per file, 3 to 6 min each. m2 and m3 move J2 and J3 together so that only one motor of the
differential turns. A is a speed ladder, for the friction against speed and the cogging. B is starts and
reversals. C is small loops: the reference swings by what would raise 0.15 to 3 times the sliding friction
through the position gain, so the motor moves from under one encoder count to a few hundred. Small, fast
motions of the arm are ruled by that friction: on slax the chirps at low levels stalled at a few counts,
and the model's friction was several times too soft there.

Keep `slow_<axis>_<A|B|C>` in each log's name: that is how the scripts pair a log with its file.
`python scripts/replay_slow.py --arm myarm` plays every slow test in the simulator against its log.

### Chirps: the drive's springs

Each chirp moves one joint from 0.7 to 30 Hz in 80 s, with the amplitude set so that the commanded torque
stays near one level. A level has to be several times the sliding friction to show the drive, so the
springs come from the strongest ones, `chirp_up_j1_hi` to `_j4_hi`: upper arm vertical, forearm level,
where the J2/J3 motors carry little standing load. There the links also couple the joints differently (J1
with J3 and J2 with J4, where the test pose of `chirp_j*` couples J1 with J4). A drive model fitted at one
pose has to predict the other.

There are no `chirp_j2_hi` and `chirp_j3_hi` files: on slax both faulted (motor 3 past its torque limit;
at the test pose it already holds 0.7 N m against gravity). The levels are lower on an arm with Barrett's
own torque limits. If `check.py` still flags a chirp, `make_session.py --arm myarm --level 0.8` makes them
all weaker.

- **Without the sensor**, `analyse_chirp.py` compares the joint's response from torque to encoder with the
  simulator's, over a grid of springs and dampings.
- **With the sensor**, `analyse_link.py` uses that the encoders are on the motors and the sensor is on the
  last link. The ratio of what it measures to what the encoders predict for a rigid arm is 1 while the
  drive is stiff and peaks where the links swing on the drive's spring. No torque unit or friction model
  is in between.

The springs are tried in steps of a factor of 2, in about 4 minutes of computing a joint. J1's is the least
certain: on a simulated arm with 8000 N m/rad there it came out at 16000. They depend on the motors' rotor
inertia (`motor_rotor`), so check that against your motors first. Use the result with
`Sim('myarm', drive='fitted')`.

### The wrist (7 joints)

Motors 5 and 6 drive J5 and J6 through a cable differential, as motors 2 and 3 drive J2 and J3. m5 and m6
move the two joints together so that only one motor turns. The joint sweeps and the one-motor sweeps
together separate the friction at the motors from the friction at the joints. The result is a level only.
The B files are there to measure how the friction rises after a reversal, as for J1-J4. No script takes
the rotor inertias out of the wrist chirps yet.

## The tour with a known mass: the torque unit

The same tour with a known mass on the flange gives each joint's torque unit. The mass goes on by hand, so
it is a run of its own:

```
python experiments/check.py --arm myarm tour --payload 0.5 0 0 0.05
robot/build/wam_excitation --trajectory experiments/out/myarm/tour.txt arms/myarm/logs/myarm_tour_mass.dat
python experiments/analyse_tour.py --arm myarm arms/myarm/logs/tour_myarm_session_1_tour.dat --payload arms/myarm/logs/myarm_tour_mass.dat --mass 0.5 --com 0 0 0.05 --write
python -m wam_sim.complete myarm
```

Give your own mass in kg and its centre in m from the middle of the flange, z out. The arm's gravity
compensation does not know the mass, so the wrist sags under it, and the program stops at 0.1 rad of lag:
keep it light and close. On slax 0.5 kg at 0.15 m passes `check.py` and 1 kg does not. With the sensor, add
`--ft` to the second command: the analysis then also prints what the sensor weighs, which checks the
sensor against the same mass.

## One file alone

```
python experiments/make_slow_tests.py --arm myarm j1
python experiments/check.py --arm myarm slow_j1_A
robot/build/wam_excitation --trajectory experiments/out/myarm/slow_j1_A.txt arms/myarm/logs/myarm_slow_j1_A.dat
```

If the arm's gains or calibration have changed since its fit, run `wam config myarm --config /etc/barrett`
first: the generators and `check.py` then use those, and the model stays the fit's.

## Dry runs

`simulate.py` plays a file in the simulator and writes the log the program would, with a tilt, a mass or
torque gains of your choosing. `excite` in place of a file is the built-in excitation. The whole path can
be tried without an arm this way:

```
python experiments/simulate.py --arm myarm excite arms/myarm/logs/myarm_excite_1.dat
python experiments/simulate.py --arm myarm tour out.dat --tilt 0.1 -0.15 --payload 0.5 0 0 0.05
```

Every analysis here is tested on simulated arms (`tests/test_experiments.py`): it must give back the
values the simulated arm was built with.

## What ran on slax

- Excitation: three runs, 12 Nov 2026.
- Slow tests: all 12, 22 Nov.
- Chirps: J1 lo/hi, J2 lo/mid, J3 lo, J4 lo/hi, 11 Dec. The J2 and J3 hi levels faulted and were
  removed.
- One session, 18 Dec (`make_session.py`, 143 min of motion, with `--ft` logging): the tour with
  and without the wrist, the chirps at both poses with the one-motor and wrist chirps, the small
  loops, and the wrist's ladders, one-motor sweeps and starts.
- Not yet run on an arm: the tour with a known mass, anything on a 4-DOF arm, and a session without the
  sensor. Those have only been tried on simulated arms.
