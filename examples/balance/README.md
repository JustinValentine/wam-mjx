# Pole balancing and swing-up

The WAM balances a pole on a passive gimbal on its tool, and swings it up from hanging, in
`wam_sim`. The arm's only input is a 7-joint position reference every 2 ms, as with libbarrett.
The pole is seen either by a simulated stereo camera or by the wrist's force/torque sensor
alone. All results are in simulation; none of this has run on an arm.

The controller is the same in both cases:

- **Estimator:** a Kalman filter on the pole's tilt and tilt rate per horizontal axis.
- **LQR:** per axis on [tilt, rate, hand offset, velocity, acceleration], with jerk as the input so
  the hand's path stays smooth. An option adds the jerk as a state, for a command that rolls off
  faster (below).
- **Workspace guard:** keeps the hand inside its reach; the hand may approach an edge only as fast
  as it can stop there.
- **IK:** turns the hand's path into joint references, offset so that libbarrett's PID outputs the
  inverse-dynamics torque of the arm and the pole along the path.
- **Swing-up:** the hand moves sideways to pump energy into the swing, with the tool's yaw held
  fixed. The LQR takes over near the top.

```
python examples/balance/model.py                       # the pole's numbers
python examples/balance/evaluate.py                    # camera: nominal + 32 random arms x 60 s
python examples/balance/evaluate.py --push --arms 16   # growing pushes at the top until it falls
python examples/balance/evaluate.py --sweep            # latency, noise, drops, pivot friction, model error
python examples/balance/demo.py --long                 # camera: swing-up, a path, pushes, a knock-down
python examples/balance/scripts/swing_eval.py --sense force --arms 16 --seed 2 --seconds 40
python examples/balance/render.py                      # videos (need MuJoCo's Filament renderer, look/)
python examples/balance/scripts/render_swing_force.py swingup_force_iris_white --size 1920 1080
```

## On the force sensor alone

The gripper is off. The pole hangs from a two-axis bearing 5 cm beyond the sensor (`--mount
bare`, or `WAM_POLE_MOUNT=bare`). The pole is 0.6 m long with 0.5 kg at the top and a light tube,
0.59 kg in all, swing period 1.5 s. The settings are `balance.force_swingup()`.

- **What is measured:** the sensor's force and its built-in accelerometer. Subtracting the mount's
  own inertial force (mass times the accelerometer reading) leaves the force the pole pulls along
  its own axis. The swing filter takes that force as a vector: its direction is undefined where
  the pull passes through zero, about 48 deg from upright.
- **Start:** the pole hangs freely for 3 s (two periods) while the sensor is zeroed. A small kick of
  the hand then starts the swing.
- **Swing-up:** the pump aims slightly below the top. At each high point it corrects its energy
  target by how far the swing fell short, so an error of a few percent in the pole's length does
  not stall it.
- **Catch:** the LQR takes over once its own predicted path from the current estimate stays inside
  the hand's reach and under 0.4 rad of tilt.
- **Balance:** a slow estimate of the tilt bias from where the hand settles. A 1 deg bias would
  otherwise park the hand 0.12 m from home.

Sensor errors drawn per arm: force noise 0.006-0.012 N/sqrt(Hz), 1/256 N steps, drift up to
0.004 N/s, scale +-1 %, rotation up to 1 deg; accelerometer noise 0.3 m/s^2, scale +-2 %, bias
+-0.1 m/s^2, rotation up to 1 deg.

Random elastic arms, pole starting from hanging (`swing_eval.py --sense force`):

| | |
|---|---|
| upright and balanced | 48 of 48 (three seeds of 16) |
| caught | about 5 s after release, first approach on 45 of 48 |
| tilt while balancing | 1.3 deg rms, estimate error 0.6 deg |
| hand from home | 33 mm rms |
| wrist torque, peak | 2.5 N m (fault level 5) |
| motors 2/3, peak | 0.65-0.75 N m (keep under 1.05) |
| hand travel | 0.35 m |
| nearest joint stop | 0.6 rad |

16 arms each:

- **Sensor errors three times worse:** all caught, 14 stayed within 5 deg, 2.1 deg rms; one arm
  reached a joint stop.
- **Pole length assumed 5 % too long / too short:** 15 / 16 upright (without the target correction
  0 / 16 and 8 / 16).
- **Pole swinging 9 deg at the start:** 16 / 16.
- **Without the accelerometer (the hand's acceleration from the commands):** the balance fails.

### Keeping the command where the model is good

On the chirps its drive was fitted to, the arm's model is within about 20 % of the real arm up to
4 Hz and is worse above. The default LQR has jerk as its input, so above its 2.6 Hz bandwidth
its command falls off only as 1/f. `balance.band_limited()` (`swing_eval.py --band-limited`, or
`s_jerk=10 s_snap=200`) carries the jerk as a sixth state and commands its rate: the bandwidth
drops to 2 Hz and the command falls off as 1/f^2 above it. Two seeds of 16 random arms, swing-up
and then balancing:

| | default | band-limited |
|---|---|---|
| upright and balanced | 32 of 32 | 32 of 32 |
| caught on a later approach | 3 | 5 |
| tilt while balancing, deg rms | 1.2-1.4 | 1.4-1.6 |
| hand from home, mm rms | 48 | 57 |
| commanded hand acceleration above 4 Hz, m/s^2 rms | 0.94 | 0.39 |
| its share of the command's power | 22-30 % | 6-9 % |
| control torque above 4 Hz, J1-J4, N m rms | 0.5 1.4 0.3 0.5 | 0.4 0.9 0.2 0.4 |

The torque above 4 Hz that remains is mostly not the balance law's: three quarters of it does not
follow the commanded acceleration. It is the joints' position loops working against friction,
cogging and encoder steps, and it stays below the sliding friction. With stiffer friction and a
stiffer drive than the model's (8 arms) the band-limited law still kept all 8 up; a slower setting
(`s_jerk=8 s_snap=150`) dropped one.

## With the camera

The default: a 1 m pole (6061 tube, 20 x 1.5 mm, two 20 mm markers, 0.30 kg at the top), the
gripper on, the pivot 0.17 m from DH frame 7. The camera runs at 200 fps with 1.5 mm noise across
and 5 mm in depth, 5 % of frames dropped and 15 ms latency.

Nominal + 32 random arms, 60 s (`evaluate.py`): 33/33 balanced rigid and elastic, tilt 0.58 deg
rms, hand 14 mm rms. The largest push recovered at the top is 0.14-0.16 N s toward or away from
the base and 0.22-0.30 N s sideways; the radial workspace runs out first. The elastic arms all
balance up to 150 ms of camera latency. These numbers were run before the wrist rotor values in
`arms/slax/arm.json` were last changed.

`demo.py --long` swings the pole up, carries it round a circle and a figure of eight, takes four
pushes and a knock-down, and swings it up again. Nominal arms with fresh hanging starts: rigid 6/6
caught (11-20 s), elastic 4/6.

## Files

- `balance.py`: the closed loop (`Config`, `Runner`, `force_swingup`).
- `model.py`: the pole, gimbal and mount on the arm's MJCF.
- `kin.py`: IK for the hand.
- `evaluate.py`: camera evaluations.
- `demo.py`: the path routines.
- `render.py`: camera videos.
- `scripts/`: the force swing-up evaluation and its video.

Outputs go to `out/`.
