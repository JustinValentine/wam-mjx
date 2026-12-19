# experiments: from a real WAM to its model

What to run on the arm, in order, and what each run gives the model. Every trajectory file is
generated here, checked in simulation, and played with `robot/wam_excitation`. Files and simulated
logs go to `experiments/out/<arm>/`. Put the arm's logs in `arms/<arm>/logs/`.

Start with the arm's folder (`arms/README.md`) and the program built on the arm's computer
(`robot/README.md`). On the arm, keep the E-stop in hand and the space clear. The program stops a
run when a joint leaves its bounds or lags the reference by 0.1 rad. It does not check the J2/J3
motors' torque, which is why `check.py` exists.

## 1. Excitation: the rigid body, the rotors, the friction

```
mkdir -p ../../arms/myarm/logs                                  # on the arm's computer, in robot/build
./wam_excitation ../../arms/myarm/logs/myarm_excite_1.dat      # three times, _1 to _3
```

60 s each, J1-J4. The program moves the arm to the start itself and holds the wrist at zero.
List the logs under `"excitation"` in `arms/myarm/arm.json`, then fit:

```
cd ident && python -m cable_ident fit --arm myarm               # writes arms/myarm/fit.json, fit.h
```

The fit prints the residual per joint and run. On slax it was 0.52, 0.59, 0.28, 0.20 N m rms
(10 Hz). From here the simulator runs (`Sim('myarm')`). To see how far it is off, score a further
run it has not seen:

```
python scripts/score_fast.py --arm myarm arms/myarm/logs/myarm_excite_4.dat
```

`cable_ident design` makes a further excitation if you want more data than the built-in one.

## 2. Slow tests: friction at low speed, reversals, cogging

```
python experiments/make_slow_tests.py --arm myarm                # 12 files: j1-j4, m2, m3; A and B each
python experiments/check.py --arm myarm                          # every file must say ok
./wam_excitation --trajectory ../../experiments/out/myarm/slow_j1_A.txt ../../arms/myarm/logs/myarm_slow_j1_A.dat
```

One axis per file, 4.5-6 min each, about an hour for all 12. m2 and m3 move J2 and J3 together so
that only one motor of the differential turns. A is a speed ladder, B is starts and reversals.
Keep `slow_<axis>_<A|B>` in each log's name: that is how the scripts pair a log with its file.

A third file per axis, C, is 3 min of small loops (`make_slow_tests.py --small` writes only these):

```
python experiments/check.py --arm myarm slow_j1_C               # also writes the simulator's run of it
python experiments/analyse_small.py --arm myarm arms/myarm/logs/myarm_slow_j1_C.dat
```

The reference swings by what would raise 0.15 to 3 times the sliding friction through the position
gain, so the motor moves from under one encoder count to a few hundred. The analysis prints, per
loop size, the friction's stiffness and its loss before it slides, beside the simulator's. Small,
fast motions of the arm are ruled by these: on slax the chirps at low levels stalled at a few
counts, and the model's friction was several times too soft there.

```
python experiments/fit_cogging.py --arm myarm --write            # arms/myarm/cog_harmonics.json
python scripts/replay_slow.py --arm myarm                        # the simulator against every slow test
```

Add `"cogging": "cog_harmonics.json", "cogging_scale": 1.0` to arm.json and replay again. A
standing torque the replay shows on one joint in every test goes into `offset_add`.

## 3. Chirps: the drive's stiffness and damping

```
python experiments/make_chirps.py --arm myarm                    # chirp_j<k>_<lo|mid|hi>, wrist_chirp_*
python experiments/check.py --arm myarm
python experiments/make_battery.py --arm myarm chirps chirp_j1_lo chirp_j1_hi chirp_j2_lo chirp_j2_mid chirp_j3_lo chirp_j4_lo chirp_j4_hi
./wam_excitation --trajectory ../../experiments/out/myarm/chirps.txt ../../arms/myarm/logs/myarm_chirps.dat
python experiments/split_battery.py --arm myarm chirps arms/myarm/logs/myarm_chirps.dat
python experiments/analyse_chirp.py --arm myarm arms/myarm/logs/chirp_j1_lo_myarm_chirps.dat chirp_j1_lo --fit
```

Each chirp moves one joint 0.7 -> 30 Hz in 80 s, with the amplitude set so that the commanded
torque stays near one level. A battery plays several files in one run. `analyse_chirp.py` prints the
joint's response from torque to encoder next to the rigid and elastic simulator's. `--fit` replays
the file over a grid of stiffness and damping. Put the estimates in arm.json (`stiffness`,
`damping_ratio`) and use `Sim('myarm', elastic=True)`.

There are no `chirp_j2_hi` and `chirp_j3_hi` files: on slax both faulted (motor 3 past its torque
limit; at the test pose it already holds 0.7 N m against gravity). If `check.py` flags a file,
lower its level in `make_chirps.py`.

`chirp_up_*` are the same about a second pose, upper arm vertical and forearm level: J1-J4 at two
levels each, both several times the sliding friction, and `chirp_up_m2`, `chirp_up_m3`, which turn
one motor of the J2/J3 differential at a time. There the J2/J3 motors carry little standing load,
and the links couple the joints differently (J1 with J3 and J2 with J4, where the test pose couples
J1 with J4). A drive model fitted at one pose has to predict the other.

## 4. The slow tour: standing torque and friction over the workspace

```
python experiments/make_tour.py --arm myarm                      # tour.txt, 8 min
python experiments/check.py --arm myarm tour
./wam_excitation --trajectory ../../experiments/out/myarm/tour.txt ../../arms/myarm/logs/myarm_tour.dat --ft
python experiments/analyse_tour.py --arm myarm arms/myarm/logs/myarm_tour.dat
```

The slow tests sit at one pose. The tour follows the excitation's path through the whole workspace
at a twelfth of its speed, there and back. The mean of the two directions is the standing torque
with no friction in it; half their difference is the friction alone. The analysis fits the standing
torque's error as a scale on each joint's gravity torque, an offset per joint and a tilt of the
base, and shows what is left.

With a known mass on the tool the same run gives each joint's torque unit:

```
python experiments/check.py --arm myarm tour --payload 0.5 0 0 0.15       # kg, then where it is in the tool frame
./wam_excitation --trajectory ../../experiments/out/myarm/tour.txt ../../arms/myarm/logs/myarm_tour_mass.dat --ft
python experiments/analyse_tour.py --arm myarm arms/myarm/logs/myarm_tour.dat --payload arms/myarm/logs/myarm_tour_mass.dat --mass 0.5 --com 0 0 0.15
```

The arm's gravity compensation does not know the mass, so the wrist sags under it, and the program
stops at 0.1 rad of lag. Keep it light and close. With `--ft` the analysis also prints what the
force sensor weighs, which checks the sensor against the same mass.

## 5. Chirps seen from the link side

```
./wam_excitation --trajectory ../../experiments/out/myarm/chirp_j1_lo.txt ../../arms/myarm/logs/myarm_chirp_j1_lo_ft.dat --ft
python experiments/analyse_link.py --arm myarm arms/myarm/logs/myarm_chirp_j1_lo_ft.dat chirp_j1_lo --fit
```

The encoders are on the motors. `--ft` adds the wrist sensor's force and acceleration to the log,
and those ride on the last link. Their ratio to what the encoders predict for a rigid arm is 1
while the drive is stiff and peaks where the links swing on the drive's spring. `--fit` gives the
stiffness and damping from that, with no torque unit or friction model in between.

## 6. The wrist

```
python experiments/make_slow_tests.py --arm myarm --wrist        # j5 j6 j7 m5 m6; A and B each
python experiments/check.py --arm myarm slow_j5_A slow_j6_A slow_j7_A slow_m5_A slow_m6_A
python experiments/analyse_wrist.py --arm myarm arms/myarm/logs/myarm_slow_{j5,j6,j7,m5,m6}_A.dat
```

Motors 5 and 6 drive J5 and J6 through a cable differential, as motors 2 and 3 drive J2 and J3.
m5 and m6 move the two joints together so that only one motor turns. The joint sweeps and the
one-motor sweeps together separate the friction at the motors from the friction at the joints.
The analysis prints a `"wrist_friction"` entry for arm.json. That is a level only. The B files
(starts and reversals) are there to measure how the friction rises after a reversal, as for J1-J4.
`make_chirps.py` writes `wrist_chirp_j5`-`j7` for the rotor inertias, and `make_tour.py --wrist`
moves the wrist during the tour.

## One session

```
python experiments/make_session.py --arm myarm                   # the files, joined into seven blocks
python experiments/check.py --arm myarm session_1_tour session_2_chirps session_3_chirps_up session_4_small session_5_wrist_joints session_6_wrist_motors session_7_wrist_starts
robot/run_session.sh myarm                                       # on the arm's computer, from the top folder
```

`run_session.sh` plays the blocks one after another with `--ft`, each into its own log:

| block | min | |
| --- | --- | --- |
| `session_1_tour` | 17 | the two tours |
| `session_2_chirps` | 16 | J1-J4 at the test pose, then the wrist's |
| `session_3_chirps_up` | 16 | J1-J4 and motors 2 and 3 at the second pose |
| `session_4_small` | 20 | small loops on J1-J4 and on motors 2 and 3 |
| `session_5_wrist_joints` | 21 | the wrist's speed ladders |
| `session_6_wrist_motors` | 25 | the wrist's one-motor tests |
| `session_7_wrist_starts` | 28 | the wrist's starts and reversals, then its small loops |

About 140 min of motion on a 7-DOF arm; the first four blocks are the arm's drive and friction,
the last three the wrist. The blocks play in one run of the program: Shift-Activate, Enter, and
Shift-Idle after the last block. A block that has its log is skipped, so after a stop the same
command carries on, and the session can be spread over several days. To play only some blocks,
keep only those in `session.list`. `make_session.py` prints the commands that cut the logs and
analyse them. The tour with a known mass stays a run of its own, since the mass goes on by hand:

```
./wam_excitation --trajectory ../../experiments/out/myarm/session_1_tour.txt ../../arms/myarm/logs/myarm_session_1_tour_mass.dat --ft
```

If the arm's gains or calibration have changed since its fit, put its configuration of today in
`arms/myarm/config_now/` (`arms/README.md`): the generators and `check.py` then use those gains,
and the model stays the fit's.

## Dry runs

```
python experiments/simulate.py --arm myarm tour out.dat --ft --tilt 0.1 -0.15 --payload 0.5 0 0 0.15
```

plays a file in the simulator and writes the log the program would, with a tilt, a mass or torque
gains of your choosing. Every analysis here is tested this way (`tests/test_experiments.py`): it
must give back the values the simulated arm was built with.

## What ran on slax

- Excitation: three runs, 12 Nov 2026.
- Slow tests: all 12, 22 Nov.
- Chirps: J1 lo/hi, J2 lo/mid, J3 lo, J4 lo/hi, 11 Dec. The J2 and J3 hi levels faulted and were
  removed.
- One session, 18 Dec (`make_session.py`, 143 min of motion, with `--ft` logging): the tour with
  and without the wrist, the chirps at both poses with the one-motor and wrist chirps, the small
  loops, and the wrist's ladders, one-motor sweeps and starts.
- Not yet run on an arm: the tour with a known mass.
