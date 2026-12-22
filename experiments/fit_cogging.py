"""The torque that repeats with motor angle (cogging), from the slow friction tests' logs.

    python experiments/fit_cogging.py [--arm slax] [--logs DIR] [--write]

DIR: the slow-test logs (default arms/<arm>/logs; experiments/make_slow_tests.py made the files).
--write: save the harmonics as arms/<arm>/cog_harmonics.json, and turn them on in arm.json if they are not
yet ("cogging", "cogging_scale": 1 = as measured).

The commanded torque along each test axis, on the steady stretches at 3 to 50 mrad/s, is fitted as
    cubic in travel (standing load) + friction by speed and direction (with a slope in travel)
    + inertia * measured acceleration + sum over the moving motors of (TM u)[m] * r_m(motor angle),
r_m = harmonics 1..12 of one motor turn. Every term is passed through the same 0.1 s smoothing.
The harmonics are fitted on the A files (j1, j4, and m2 with m3) and then used, unchanged, on every
log; the table shows how much of each log's residual they take out. Fitting them on j2 with j3 is
degenerate: both motors turn at the same rate there, so their terms cannot be told apart.
"""
import argparse
import json
import os
import re

import numpy as np

from common import save     # (common also puts the repository on the path)

K = 12                                                     # harmonics per motor turn


def f(x):
    k = np.ones(25) / 25
    return np.convolve(np.convolve(x, k, 'same'), k, 'same')


def load(test, path, ref_path, TM, vmax=0.051):
    from wam_sim.logs import load_log
    L = load_log(path)
    ref = np.loadtxt(ref_path)                             # t q1-q4 dq1-dq4: the file the arm played
    meta = json.load(open(ref_path[:-4] + '.json'))
    t, q, tau = L['t'], L['q'][:, :4], L['tau'][:, :4]
    u, c = np.array(meta['direction']), np.array(meta['centre'])
    s = (q - c) @ u / (u @ u)
    T = tau @ u
    rs = np.interp(t, ref[:, 0], (ref[:, 1:5] - c) @ u / (u @ u))
    rv = np.interp(t, ref[:, 0], ref[:, 5:9] @ u / (u @ u))
    sg = np.sign(np.where(np.abs(rv) > 1e-5, rv, 0.0))
    start = np.r_[0, np.flatnonzero(np.diff(sg) != 0) + 1]
    run0 = np.zeros(len(t), int)
    run0[start] = start
    run0 = np.maximum.accumulate(run0)
    settled = np.abs(rs - rs[run0]) > meta['trans'] + 0.004
    speeds = sorted({p['speed'] for p in meta['parts'] if p['kind'] in ('pass', 'range') and p['speed'] <= vmax})
    cls = np.full(len(t), -1)
    for p in meta['parts']:
        if p['kind'] in ('pass', 'range') and p['speed'] <= vmax:
            i0, i1 = np.searchsorted(t, p['t0']), np.searchsorted(t, p['t1'])
            ok = settled[i0:i1] & (np.abs(np.abs(rv[i0:i1]) - p['speed']) < 0.02 * p['speed'])
            cls[i0:i1] = np.where(ok, speeds.index(p['speed']), -1)
    keep = cls >= 0
    keep[:60] = False
    keep[-60:] = False
    keep &= f(keep.astype(float)) > 0.999                  # the whole smoothing window around a sample is steady too
    acc = np.gradient(np.gradient(f(s), 0.002), 0.002)
    return dict(name=test, t=t, s=s, q=q, T=T, sgn=sg, cls=cls, keep=keep, acc=acc, u=u, c=c, speeds=speeds,
                gains=TM @ u, th=q @ TM.T)


def nuisance(d):
    s, sg = d['s'], d['sgn']
    cols = [f(s ** k) for k in range(4)] + [f(sg * (d['cls'] == i)) for i in range(len(d['speeds']))] + [f(sg * s), d['acc']]
    return np.stack(cols, 1)[d['keep']]


def harmonics(d, m):
    th = d['th'][:, m]
    return np.stack([f(g(k * th)) for k in range(1, K + 1) for g in (np.cos, np.sin)], 1)[d['keep']] * d['gains'][m]


def fit(ds, motors):
    """Harmonics shared by `motors`; each log its own nuisance terms."""
    blocks, ys, sl, n0 = [], [], [], 0
    for d in ds:
        N = nuisance(d)
        sl.append((n0, n0 + N.shape[1]))
        n0 += N.shape[1]
        blocks.append(N)
        ys.append(f(d['T'])[d['keep']])
    rows = []
    for i, d in enumerate(ds):
        Z = np.zeros((len(ys[i]), n0))
        Z[:, sl[i][0]:sl[i][1]] = blocks[i]
        rows.append(np.hstack([Z] + [harmonics(d, m) for m in motors]))
    A, y = np.vstack(rows), np.concatenate(ys)
    th, *_ = np.linalg.lstsq(A, y, rcond=None)
    return {m: th[n0 + 2 * K * i:n0 + 2 * K * (i + 1)] for i, m in enumerate(motors)}, [th[a:b] for a, b in sl]


def score(d, H):
    """Residual rms of a log with only its own nuisance terms, and with the given harmonics taken out first."""
    N = nuisance(d)
    y = f(d['T'])[d['keep']]
    R = sum(harmonics(d, m) @ H[m] for m in H if abs(d['gains'][m]) > 1)
    r0 = y - N @ np.linalg.lstsq(N, y, rcond=None)[0]
    th1 = np.linalg.lstsq(N, y - R, rcond=None)[0]
    r1 = y - R - N @ th1
    return r0.std(), r1.std(), np.ptp(R) / 2, th1, d['keep'].sum() / 500


def amps(h):
    return np.hypot(h[0::2], h[1::2])


def show(m, h, joint_gain):
    a = amps(h)
    top = np.argsort(a)[::-1][:4]
    print('  motor %d: ripple at the motor, harmonics 1..%d of a turn (mN m): %s' % (m + 1, K, ' '.join('%.1f' % (1e3 * x) for x in a)))
    print('           largest: %s; at the joint side that is +-%.2f N m (x%.1f)' % (
        ', '.join('%d per turn %.1f mN m' % (k + 1, 1e3 * a[k]) for k in top), joint_gain * np.sqrt((a ** 2).sum()), joint_gain))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--logs')
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    from wam_sim.arm import Arm
    from wam_sim.logs import slow_tests
    arm = Arm(a.arm)
    TM = arm.TM
    tests = {t: (p, r) for t, p, r in slow_tests(a.arm, a.logs) if re.fullmatch(r'(j[1-4]|m[23])_[AB]', t)}
    need = ('j1_A', 'j4_A', 'm2_A', 'm3_A')
    missing = [t for t in need if t not in tests]
    if missing:
        raise SystemExit('missing slow-test logs in %s: %s. Each log\'s name must hold its file\'s, e.g. %s_slow_j1_A.dat'
                         % (a.logs or os.path.join(arm.dir, 'logs'), ' '.join('slow_' + t for t in missing), a.arm))
    L = {t: load(t, *tests[t], TM) for t in tests}
    H = {}
    for t, m in (('j1_A', 0), ('j4_A', 3)):
        h, nu = fit([L[t]], [m])
        H.update(h)
        d = L[t]
        print('%s alone (%.0f s used, motor turns %.1f): inertia %.2f kg m^2' % (
            t, d['keep'].sum() / 500, np.ptp(d['th'][d['keep'], m]) / 2 / np.pi, nu[0][-1]))
        show(m, h[m], abs(TM[m, m]))
    h, nu = fit([L['m2_A'], L['m3_A']], [1, 2])
    H.update(h)
    print('m2_A and m3_A together: inertia %.2f, %.2f kg m^2' % (nu[0][-1], nu[1][-1]))
    show(1, h[1], abs(TM[1, 1]))
    show(2, h[2], abs(TM[2, 1]))
    print('\nUsed unchanged on every log (N m rms along the axis, steady stretches at 3-50 mrad/s, after its own cubic,'
          ' friction and inertia):')
    print('  log     without   with the ripple taken out   size of the predicted ripple   inertia   used')
    for t in sorted(L):
        r0, r1, amp, th, sec = score(L[t], H)
        print('  %-6s  %.3f     %.3f                       +-%.2f                        %5.2f     %.0f s%s' % (
            t, r0, r1, amp, th[-1], sec, '   (fitted on this log)' if t in need else ''))
    if a.write:
        path = os.path.join(arm.dir, 'cog_harmonics.json')
        json.dump({str(m): H[m].tolist() for m in H}, open(path, 'w'))
        print('wrote', path)
        changes = {k: v for k, v in (('cogging', 'cog_harmonics.json'), ('cogging_scale', 1.0)) if k not in arm.spec}
        if 'cog' in arm.spec.get('ranges', {}):            # [0, 0] of an arm not measured: no cogging in random arms
            changes['ranges'] = {k: v for k, v in arm.spec['ranges'].items() if k != 'cog'}
        if changes:
            save(arm, changes, 'fit_cogging.py', [tests[t][0] for t in need])


if __name__ == '__main__':
    main()
