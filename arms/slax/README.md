# slax

A 7-DOF WAM with a Barrett 6-axis force/torque sensor and a Robotiq 2F-140 gripper (`ft_tool.conf`:
the sensor, the gripper and its mount, 1.18 kg).

The fit comes from three 60 s runs of the built-in excitation (12 Nov 2026, wrist held at zero). The
values in `arm.json` that the fit does not give, and where they come from:

- **`torque_unit` 0.8:** commanded over real torque. It is one number for the whole arm: only a
  uniform scale keeps the physical model exactly equivalent to the fit (a per-joint scale is not a
  rigid body). Known masses on J2 gave 0.83, and the identified gravity is 0.79-0.81 of the
  catalogue's. J3 and J4 are not settled (0.61-0.93 depending on the method). The wrist's unit has
  not been measured and is taken the same.
- **`joint_gain` J6 0.8 / 0.66:** over the slow tests, with the wrist holding still, J6's commanded
  holding torque is 0.66 of the catalogue wrist and tool's weight, not 0.8 (correlation 0.99). J5 and
  J7 carry too little load there to tell. A controller's feedforward for joint j is
  `torque_unit / joint_gain[j]` times the real torque (`wam_sim.sim.unit_joints`).
- **`offset_add` J1 +0.45 N m:** a standing torque on J1 that the fit gives as 0.05 N m. It was
  found in teleoperation sessions over several days (+0.41 to +0.67) and confirmed on the slow tests,
  which the fit never saw. A J4 offset of -0.2 N m was rejected on the same data.
- **`cogging_scale` 1:** the measured cogging (6 cycles per motor turn on motors 1-3, 1 and 2 per
  turn on motor 3; 0.2-0.4 N m at the joints), from the slow tests. In the replay of the same tests it takes the median
  torque error on J1-J4 from 0.21, 0.38, 0.46, 0.19 to 0.07, 0.34, 0.47, 0.20 N m. Its phase holds
  only until the arm is next zeroed.
- **`motor_rotor` 9.29e-5 kg m^2:** the J1-J4 motors' rotor inertia stored in the CANopen pucks
  (929 g cm^2). The rigid model keeps the fit's own rotors; this value is for the elastic drive.
- **`wrist_rotor`:** not measured; the arm's pucks store no inertia. J5 and J6 take 1e-5 kg m^2 as
  a placeholder. J7's motor has about 0.37 of J5/J6's torque constant (the pucks' IPNM), so J7 is
  1e-5 x 0.37^1.5 = 2.3e-6. They matter for stability: at q6 = 0, J5 and J7 are coaxial, and
  libbarrett's derivative term (kd 0.5 on J5) is unstable below about 5e-4 kg m^2 at the joint.
- **`stiffness` 4000, 40000, 4000, 4000 N m/rad:** 4000 matches Barrett's static endpoint stiffness
  (4.5-6.8 kN/m) and a J4 estimate of 3000-5700 N m/rad from tip data. J2 at 4000 put a mode at
  6-9 Hz that the measured tool motion does not show; at 40000 both agree.
- **`damping_ratio` 0.1:** not measured; the ratio of the rotor-on-spring mode.

## `drive.json`, `ft.json`

- **Springs, damping, rotors, friction level, wrist friction:** from the chirps of 18 Dec 2026 at two
  poses.
- **`motor_stall`, `motor_top_speed`:** 0.94 N m at rest (commanded, at the motor) falling in a
  straight line to zero at 69 rad/s. From 14 pole runs of 20-21 Dec in which J1 was asked for more
  than it gave. Fitted without the five runs used to check it: 0.84 N m and 69 rad/s.
- **`offset_add`:** J1 0, J2 -0.65 N m (tour of 18 Dec). On the pole runs of 21 Dec J1 agrees within
  0.1 N m; J2 is still 0.7-1.0 N m off, part of which may be the tool's mass. Its range covers this.
- **`ft.json`:** noise at rest and the accelerometer's delay from the runs of 21 Dec. The scale, tilt
  and bias ranges are estimates of what is left after calibration, not measurements.

## Checks

```
python scripts/replay_slow.py --logs DIR     # the slow tests of 22 Nov 2026 (a few minutes)
python scripts/score_fast.py RUN.dat ...     # an excitation run's torque error
```

The torque error of the replay, median over the 12 slow tests (J1-J4, N m):

| | | | | |
| --- | --- | --- | --- | --- |
| the simulator | 0.07 | 0.35 | 0.47 | 0.20 |
| the fit alone | 0.80 | 0.38 | 0.46 | 0.16 |
| no friction | 1.83 | 1.01 | 0.80 | 0.39 |

On an excitation run the fit never saw: 0.54, 0.59, 0.28, 0.16 N m rms below 10 Hz. libbarrett's
catalogue model gives 1.89, 4.89, 1.42, 1.49 N m on the same run.

The logs are not in this repository.

## The wrist gains

`config/wam7w.conf` sets the wrist's position gains to kp 20, 10, 8. At 5, 5, 2.5 only one motor of
the J5/J6 differential turned under load.

## The arm today

`config/` is the arm as it was for the fit and the slow tests (11-22 Nov 2026). `config_now/` is
the arm since: J5 and J6 kp 30 and 25 and J4 kd 2.0 (23 Nov), and a new zero and gravity
calibration after the cables were re-tensioned (6 Dec). The chirps of 11 Dec ran on these. The
joint zeros moved by up to 0.075 rad in the wrist and 0.042 rad on J3, and the friction is higher
than the fit's since the tensioning; the model has not been refitted to either.
