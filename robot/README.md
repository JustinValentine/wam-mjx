# robot: the program that runs on the arm

`wam_excitation` runs the experiments of `experiments/` on a WAM with libbarrett (4- or 7-DOF)
and logs what the arm did.

```
wam_excitation LOG                     the built-in 60 s Fourier excitation of J1-J4
wam_excitation --trajectory FILE LOG   play a trajectory file, log every joint at 500 Hz
                 ... FILE LOG FILE LOG  several files in one run, each into its own log
                 ... FILE LOG --ft     and log the wrist's force/torque sensor with it
                 ... --ft --ft-zero S  zero the sensor at rests, at most every S seconds (default 60)
```

- **Built-in run:** J1-J4 follow a fixed Fourier trajectory (5 harmonics, 20 s period) under
  velocity control. The wrist is held at its start angles. The log is t q1-q4 tau1-tau4 at
  250 Hz. Afterwards the arm moves to zero and then home. This is the run the dynamics fit
  needs (`ident/`).
- **File run:** the arm moves to the file's start and waits for Enter. It then plays the file
  under position control and moves home, showing the time played as it goes. Joints the file
  does not give (the wrist, with a J1-J4 file) are held at zero. The log is
  t q1-qN dq1-dqN tau1-tauN of every joint, at 500 Hz. The file holds rows of t q1-q4 dq1-dq4,
  or t q1-q7 dq1-dq7 on a 7-DOF arm, at a fixed rate; the program interpolates.
- **Several files:** they play back to back with one Shift-Activate, one Enter and one
  Shift-Idle. All are checked before the arm moves. After each file the arm moves to the next
  file's start and holds there while that file's log is written.
- **`--ft`:** needs Barrett's force/torque sensor on the arm's CAN bus. The log gets ten more
  columns: force (N), torque (N m), acceleration (m/s^2), and a mark: 1 when the row holds a new
  reading, 2 where the sensor was zeroed. The sensor is read without waiting, so a late reply
  never holds up the control loop. The program refuses to start if it finds no sensor.
- **Zeroing:** the sensor's zero drifts as it warms. It is zeroed before the file plays, and
  again at rests in the file of 3 s or more once the last zero is `--ft-zero` seconds old
  (default 60; 0 means only before each file). After a zero the sensor reports exactly zero for
  about 1.4 s, then its readings start from zero again.

Safety:

- **Files that are refused:** a joint outside its bounds, or faster than 1 rad/s on J1-J4 or
  2 rad/s on J5-J7.
- **Bounds:** J1 +-2.4, J2 +-1.8, J3 +-2.5, J4 -0.8 to 3.0, J5-J7 +-0.5 rad.
- **When a run stops:** if a joint leaves its bounds, or in a file run lags the reference by more
  than 0.1 rad. The arm then holds where it is. In a file run the log of what ran is written at
  once, as `LOG_stopped.dat`, and the files after it are not played. Idling the arm while a file
  plays stops the run this way: wait for "The run is over" before Shift-Idle.
- **What the program does not check:** the J2/J3 motors' torque. Check every file in simulation
  first (`experiments/check.py`).
- Every run needs Shift-Activate. The program waits for Shift-Idle before it exits. Clear the
  space and keep the E-stop in hand.

## Build

Needs libbarrett, Boost and Eigen, on the computer that runs the arm.

```
cd robot
mkdir build && cd build
cmake .. -DBARRETT_PREFIX=/usr/local      # where libbarrett is installed (share/barrett/barrett-config.cmake)
make
```

## Run

libbarrett reads the arm's configuration from `~/.barrett/default.conf`, or from the file named
by `BARRETT_CONFIG_FILE`.

```
./wam_excitation logs/myarm_excite_1.dat
./wam_excitation --trajectory ../../experiments/out/myarm/chirp_j1_lo.txt logs/myarm_chirp_j1_lo.dat
```

`run_session.sh ARM` plays a whole session of files in one run, each block into its own log
(`experiments/README.md`). Blocks whose logs exist are skipped, so the same command carries on
after a stop.

`EXCITATION_RT_CPU=n` pins the control thread to CPU n. The program also holds every CPU out of
its deep idle states while it runs (`/dev/cpu_dma_latency`, needs permission to open it) and
locks its memory. Outside Xenomai libbarrett runs its 500 Hz loop as an ordinary thread, so the
program raises it to real-time priority itself (`lib/rt_thread.h`).

## Status

- **The built-in run** is the program that recorded the identification data of `arms/slax`
  (three runs, 12 Nov 2026).
- **J1-J4 files** have run on that arm: the slow friction tests (22 Nov) and the chirps (11 Dec).
- **7-joint files** (the wrist tests), **`--ft`** with its zeroing, and several files in one run
  have run on that arm (18 Dec).
