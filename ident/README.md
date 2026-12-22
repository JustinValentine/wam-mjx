# Dynamics identification (`cable_ident`)

Fits an arm's J1-J4 dynamics from its excitation logs and writes `arms/<arm>/fit.json`, which
the simulator builds its links, rotors and friction from, and `fit.h`, the same parameters as a
C++ header for `wam_sim/native/cable_drive_model.h`.

## Model

    tau = W(q, dq, ddq) beta            rigid body, 22 base parameters
        + TM^T diag(I) TM ddq           motor rotors
        + TM^T f(TM q) + f_J2,J3(q)     cable friction: Jenkins elements
        + TM^T diag(v) TM dq            viscous friction at the motors
        + offset                        per joint

`TM` maps joint angles to motor angles. Motors 2 and 3 drive J2 and J3 together through the
cable differential, so the friction is placed in motor coordinates, with a second bank on J2
and J3.

The WAM's cable capstans have no backlash, and the motor encoders see the joint's motion
amplified 18 to 42 times. After a reversal the friction rises with how far the motor has turned,
not with how fast. Each friction element is a spring of slip displacement `delta` in series with
a Coulomb slider of force `w`:

    z <- clamp(z + dx, -delta, delta)        f = sum_i w_i z_i / delta_i

The slip displacements are a fixed grid (5 to 170 encoder counts), so the model is linear in `w`.
The elements are driven by position increments and do not chatter with velocity noise at rest.
With `w >= 0` each element is passive.

## Fit

    min  sum_j w_j ||G_j theta - y_j||^2 / N
         + sum_i lambda_i D_logdet(J_i, J_i^CAD) + s sum_k (w_k - w_k+1)^2
    s.t. J_i >= eps I  (links 1-4),   w >= 0,  v >= 0,  I >= 0

One semidefinite program (`cable_ident/ident.py`, solved with Clarabel):

- the pseudo-inertia constraints keep the rigid body physically realizable (Wensing et al.);
- the log-determinant divergence to the CAD model regularizes links 1-3 (Lee et al.). Link 4
  carries the wrist and gets no prior;
- nonnegative element forces keep the friction passive.

By default the data passes through libbarrett's own signal chain before the fit: its velocity filter, an
acceleration filter, encoder increments for the elements. That suits a model that runs inside the
controller, behind the same filters. For a simulator it makes the inertias too small: the acceleration
filter lags and loses amplitude. On a simulated 4-DOF arm the inertia seen at J3 and J4 came out 19 and
31 % low. `--zero-phase` takes the derivatives without delay (9 and 3 % high on the same logs). `wam fit`
uses it. The fit in `arms/slax` was made without it.

`--cogging` first subtracts the motors' cogging, once `experiments/fit_cogging.py` has measured it.

## Commands

For a new arm use `wam fit myarm` (`arms/README.md`). It checks the logs, runs `fit` below, and gives the
simulator the result. The commands here run from this folder (`ident/`). The motor ratios come from the arm's
own configuration.

| Command | What it does |
| --- | --- |
| `python -m cable_ident fit --arm NAME` | fits the logs listed under `"excitation"` in `arms/NAME/arm.json`; writes `arms/NAME/fit.json` and `fit.h` (`--out-dir` elsewhere) |
| `python -m cable_ident hysteresis --arm NAME` | friction after reversals against displacement and against time |
| `python -m cable_ident design --arm NAME --out FILE` | a further excitation: D-optimal against the data already fitted, inside the joint ranges less `--margin`, with reversal ladders; plays with `wam_excitation --trajectory` |

The logs come from `robot/wam_excitation` (see `experiments/README.md`). Both of its formats are
read: the built-in run's (t, q1-q4, tau1-tau4 at 250 Hz) and a file run's (t, q, dq, tau of every
joint at 500 Hz). Several runs are stacked into one fit, not averaged.

`cv` and `ablate` are for teleoperation recordings (ROS bags listed under `"bags"` in arm.json,
folder `CABLE_IDENT_BAGS`; needs `pip install rosbags`); the simulator's model needs none.

The fit of the arm in `arms/slax` (three 60 s runs, wrist held at zero) leaves 0.52, 0.59, 0.28,
0.20 N m rms on J1-J4 below 10 Hz; on a held-out run of the same excitation it is 0.54, 0.59,
0.28, 0.16 (`scripts/score_fast.py`).

## References

- P. M. Wensing, S. Kim, J.-J. E. Slotine. Linear matrix inequalities for physically consistent
  inertial parameter identification: a statistical perspective on the mass distribution. IEEE
  RA-L, 2018.
- T. Lee, P. M. Wensing, F. C. Park. Geometric robot dynamic identification: a convex programming
  approach. IEEE T-RO, 2020.
- C. D. Sousa, R. Cortesão. Physical feasibility of robot base inertial parameter identification:
  a linear matrix inequality approach. IJRR, 2014.
