"""Join trajectory files into one, so they play in one run: one Enter, one Shift-Idle.

    python experiments/make_battery.py [--arm slax] NAME FILE ...     (FILE without .txt)
    python experiments/make_battery.py chirps chirp_j1_lo chirp_j1_hi chirp_j2_lo chirp_j2_mid chirp_j3_lo chirp_j4_lo chirp_j4_hi

writes experiments/out/<arm>/NAME.txt and NAME.json (where each file starts). Between files the
arm holds 2 s, moves to the next start (minimum jerk, at most 0.4 rad/s) and holds 2 s. The program
stops the whole run at its first fault; the separate files are still there to finish from. Cut the
log afterwards with split_battery.py.

Files of 4 and of 7 joints, at 100 and 500 Hz, can be mixed. The battery has 7 joints if any file
has (a 4-joint file then holds the wrist at zero) and the rate of its fastest file (the others are
interpolated, as the program would). make_session.py builds the batteries of a whole session.
"""
import argparse
import json
import os

import numpy as np

from common import LOWER, MAX_SPEED, UPPER, out_dir

HOLD, V_MOVE = 2.0, 0.4


def move(a, b, dt):
    d = np.abs(b - a).max()
    T = max(3.0, 1.875 * d / V_MOVE)                      # peak speed of a minimum-jerk move: 1.875 d / T
    s = np.arange(1, int(round(T / dt)) + 1) * dt / T
    p = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    v = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T
    return a + p[:, None] * (b - a), v[:, None] * (b - a)


def join(arm, name, files):
    """Write the battery NAME from the arm's FILES. Returns (duration s, runs, joints)."""
    out = out_dir(arm)
    raw = [np.loadtxt(os.path.join(out, f + '.txt')) for f in files]
    for f, x in zip(files, raw):
        assert x.shape[1] in (9, 15), '%s: not a file of 4 or 7 joints' % f
    nj = max((x.shape[1] - 1) // 2 for x in raw)
    dt = round(min(x[1, 0] - x[0, 0] for x in raw), 6)
    qs, vs, runs = [], [], []
    n = 0
    for f, x in zip(files, raw):
        k = (x.shape[1] - 1) // 2
        t = np.arange(int(round((x[-1, 0] - x[0, 0]) / dt)) + 1) * dt
        q, v = np.zeros((len(t), nj)), np.zeros((len(t), nj))
        for j in range(k):
            q[:, j] = np.interp(t, x[:, 0] - x[0, 0], x[:, 1 + j])
            v[:, j] = np.interp(t, x[:, 0] - x[0, 0], x[:, 1 + k + j])
        if qs:
            last = qs[-1][-1]
            still = int(round(HOLD / dt))
            for part in ((np.tile(last, (still, 1)), np.zeros((still, nj))), move(last, q[0], dt),
                         (np.tile(q[0], (still, 1)), np.zeros((still, nj)))):
                qs.append(part[0])
                vs.append(part[1])
                n += len(part[0])
        runs.append(dict(name=f, t0=round(n * dt, 3), duration=round((len(q) - 1) * dt, 3)))
        qs.append(q)
        vs.append(v)
        n += len(q)
    q, v = np.vstack(qs), np.vstack(vs)
    t = np.arange(len(q)) * dt
    speed = np.abs(np.diff(q, axis=0)).max(0) / dt
    assert (speed < 0.9 * MAX_SPEED[:nj]).all(), speed
    assert (q >= LOWER[:nj] + 0.05).all() and (q <= UPPER[:nj] - 0.05).all(), 'within 0.05 rad of the bounds'
    with open(os.path.join(out, name + '.txt'), 'w') as f:
        f.write('# the arm alone: %s; t q1-q%d dq1-dq%d\n' % (' '.join(files), nj, nj))
        for i in range(len(t)):
            f.write('%.3f %s %s\n' % (t[i], ' '.join('%.7f' % x for x in q[i]), ' '.join('%.7f' % x for x in v[i])))
    first = json.load(open(os.path.join(out, files[0] + '.json')))
    centre = (list(first.get('centre') or q[0]) + [0.0] * 7)[:7]
    json.dump(dict(runs=runs, duration=round(t[-1], 3), centre=centre, joints=nj),
              open(os.path.join(out, name + '.json'), 'w'), indent=1)
    return t[-1], runs, nj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name')
    ap.add_argument('files', nargs='+')
    ap.add_argument('--arm', default='slax')
    a = ap.parse_args()
    T, runs, nj = join(a.arm, a.name, a.files)
    print('%s.txt: %.1f min, %d joints' % (a.name, T / 60, nj))
    for r in runs:
        print('  %-14s at %7.1f s, %5.1f s' % (r['name'], r['t0'], r['duration']))


if __name__ == '__main__':
    main()
