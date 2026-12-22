"""Wrist friction from the wrist's slow tests (make_slow_tests.py --wrist: slow_j5_A ... slow_m6_A).

    python experiments/analyse_wrist.py [--arm slax] LOG ... [--write]

LOG: the program's logs of the A tests (speed ladders), each with its file's name in its own (e.g.
myarm_slow_m5_A.dat). Each ladder passes both ways at 3 ... 200 mrad/s. Half the difference of the
commanded torque between the two directions is the friction at that speed.

J5 and J6 are driven by motors 5 and 6 through a cable differential, as J2 and J3 are by motors 2
and 3. So the friction is fitted where it arises: at each motor (a level and a slope against the
motor's speed) and at the joint side of the differential (a level at J5 and at J6):
    motor m:  coulomb_m + viscous_m |motor speed|        joint J5, J6:  joint_i
A sweep of J5 or J6 alone turns both motors and one joint; a one-motor sweep turns one motor and
both joints. The four together (j5, j6, m5, m6) give the four levels; with fewer, the motors' and
the joints' parts cannot be told apart.

Prints the fit, what it leaves of each log, and the entry for the arm's arm.json:
    "wrist_friction": {"coulomb": [...], "viscous": [...], "joint": [...]}     commanded units
(--write puts it there), which the model builder turns into dry and viscous friction on the wrist's motors and joints. That
is a level, without a cable drive's gradual rise after a reversal: the B tests (starts and
reversals) are there to measure that rise, for friction elements like those of J1-J4.
"""
import argparse
import json
import os
import re

import numpy as np
from scipy.optimize import nnls

from common import load_log, need_wrist, out_dir, read, save


def passes(log, meta):
    """Per speed: (speed along the axis, joint velocity direction (3,), half the torque difference
    between the two directions (3,)). The two directions are compared over the same measured travel
    (the middle 70 % of the stroke), not the same times: the wrist's soft position loop lags by
    several mrad either way, and gravity over that lag would pass for friction."""
    t, tau = log['t'], log['tau'][:, 4:7]
    u = np.asarray(meta['direction'], float)
    x = (log['q'][:, :len(u)] - np.asarray(meta['centre'])) @ u / (u @ u)      # travel along the axis
    acc = {}
    for p in meta['parts']:
        if p['kind'] != 'pass':
            continue
        mid, half = 0.5 * (p['lo'] + p['hi']), 0.35 * (p['hi'] - p['lo'])
        k = (t >= p['t0']) & (t < p['t1']) & (np.abs(x - mid) < half)
        # a line in the travel, read at the middle: the same point for both directions
        acc.setdefault((p['speed'], p['direction']), []).append([np.polyval(np.polyfit(x[k] - mid, tau[k, i], 1), 0.0) for i in range(3)])
    out = []
    for s in sorted({k[0] for k in acc}):
        f, b = np.mean(acc[(s, 1)], 0), np.mean(acc[(s, -1)], 0)
        out.append((s, u[4:7], 0.5 * (f - b)))
    return out


def fit(arm, logs):
    """logs: [(name, log, meta)]. Returns coulomb (3,) and viscous (3,) at motors 5-7, joint (2,) at J5
    and J6 (commanded units; NaN where the logs cannot tell), and per log the rms of the friction torque
    (N m at the joints) and of what the fit leaves.

    Each joint's torque difference is the motors' friction through the differential plus the joint's own:
        tau_i = sum_m TM[m, i] (coulomb_m sign(w_m) + viscous_m w_m) + joint_i sign(dq_i)
    A motor or joint at rest holds anywhere inside its friction, so its part is unknown; those
    unknowns are projected out of each pass before the fit."""
    from wam_sim.arm import Arm
    A = Arm(arm)
    TMw = A.j2mp[4:7, 4:7]
    R, y, tags = [], [], []
    for name, log, meta in logs:
        for s, d, half in passes(log, meta):
            dq = d * s
            wm = TMw @ dq
            still_m, still_j = np.abs(wm) < 1e-9, np.abs(dq[:2]) < 1e-9
            Rp = np.zeros((3, 8))                                 # columns: coulomb 3, viscous 3, joint 2
            Rp[:, 0:3] = TMw.T * np.where(still_m, 0.0, np.sign(wm))
            Rp[:, 3:6] = TMw.T * wm
            Rp[0, 6], Rp[1, 7] = np.sign(dq[0]), np.sign(dq[1])
            S = np.concatenate([TMw.T[:, still_m], np.eye(3)[:, :2][:, still_j]], 1)    # what is at rest
            N = np.eye(3) if S.shape[1] == 0 else np.linalg.svd(S, full_matrices=True)[0][:, np.linalg.matrix_rank(S):]
            R.append(N.T @ Rp)
            y.append(N.T @ (half * A.gain[4:7]))
            tags += [name] * N.shape[1]
    R, y, tags = np.concatenate(R), np.concatenate(y), np.array(tags)
    scale = np.array([1.0] * 3 + [100.0] * 3 + [10.0] * 2)       # so the columns are of one size
    cols = np.ones(8, bool)
    if np.linalg.matrix_rank(R[:, :8] / scale, tol=1e-6) < np.linalg.matrix_rank((R / scale)[:, :6], tol=1e-6) + 2:
        cols[6:] = False                                          # the logs cannot tell motors from joints
    cols &= np.abs(R).sum(0) > 0
    x = np.full(8, np.nan)
    x[cols] = nnls((R / scale)[:, cols], y)[0] / scale[cols]
    left = y - R[:, cols] @ x[cols]
    res = {n: (float(np.sqrt((y[tags == n] ** 2).mean())), float(np.sqrt((left[tags == n] ** 2).mean()))) for n in dict.fromkeys(tags)}
    return x[0:3], x[3:6], x[6:8], res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--write', action='store_true', help='write "wrist_friction" into the arm\'s arm.json')
    a = ap.parse_args()
    from wam_sim.arm import Arm
    need_wrist(Arm(a.arm), 'the wrist friction')
    out = out_dir(a.arm)
    logs = []
    for path in a.logs:
        m = re.search(r'slow_(j[567]|m[56])_A', os.path.basename(path))
        if not m:
            raise SystemExit('%s: the log\'s name must hold the file it played (slow_j5_A ... slow_m6_A)' % path)
        logs.append((m.group(0), load_log(path), read(os.path.join(out, m.group(0) + '.txt'))[2]))
    c, v, cj, res = fit(a.arm, logs)
    cell = lambda x, f: '%9s' % ('-' if np.isnan(x) else f % x)
    print('motor                                5         6         7')
    print('coulomb (N m at the motor)        ' + ' '.join(cell(x, '%.4f') for x in c))
    print('viscous (N m s/rad at the motor)  ' + ' '.join(cell(x, '%.6f') for x in v))
    print('joint side of the differential (N m at J5, J6)  ' + ' '.join(cell(x, '%.4f') for x in cj))
    for name, (size, left) in res.items():
        print('  %-16s friction %.3f N m rms at the joints, left by the fit %.3f' % (name, size, left))
    if np.isnan(cj).any() and not np.isnan(c[:2]).any():
        print('the motors\' and the joints\' friction of the J5/J6 differential cannot be told apart from these logs: it is all put on')
        print('the motors. The four sweeps j5, j6, m5 and m6 together separate them.')
    if not np.isnan(c).any():
        entry = dict(coulomb=[round(float(x), 5) for x in c], viscous=[round(float(x), 7) for x in v])
        if not np.isnan(cj).any():
            entry['joint'] = [round(float(x), 4) for x in cj]
        print('arm.json:  "wrist_friction": %s' % json.dumps(entry))
        if a.write:
            save(Arm(a.arm), dict(wrist_friction=entry), 'analyse_wrist.py', a.logs)
    elif a.write:
        print('nothing written: the friction of all three motors needs the j5, j6 and j7 logs')


if __name__ == '__main__':
    main()
