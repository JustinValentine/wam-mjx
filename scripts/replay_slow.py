"""Closed-loop replay of the slow friction tests (experiments/make_slow_tests.py), held out from the fit.

Each test file is played through the simulated position controller exactly as
wam_excitation --trajectory played it on the arm (J1-J4 follow the file, the
wrist holds where it started), and the simulated commanded torque and tracking
error are compared with the logged ones. A second run without the friction
elements and offsets shows what the friction model is worth, and the fit as
delivered (without the arm's corrections, arm.json) what the corrections are worth.

    python scripts/replay_slow.py [--arm slax] [--logs DIR] [--elastic] [--stock] [test ...]

test: e.g. j1_A m3_B; default: every slow-test log in DIR (default arms/<arm>/logs).
--elastic: the elastic J1-J4 drive (Sim(elastic=True)).
--stock: also the arm as libbarrett ships it (catalogue inertias, no rotors, no friction, unit 1).
Writes experiments/out/<arm>/replay_slow[_elastic][_stock].json and prints a table (N m, commanded units; mrad).
"""
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.signal as ss

jax.config.update('jax_enable_x64', True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from wam_sim.logs import load_log, slow_tests          # noqa: E402
from wam_sim.sim import Sim                             # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SETTLE = 8.0             # s: the files hold their start this long; compare after it


def lp(x, fc=10.0, T=0.002):
    b, a = ss.butter(2, fc * 2 * T)
    return ss.filtfilt(b, a, x, axis=0)


def references(log, ref):
    t = log['t'] - log['t'][0]
    r = np.tile(log['q'][0], (len(t), 1))
    for j in range((ref.shape[1] - 1) // 2):            # the joints the file gives: 4, or 7 for the wrist's files
        r[:, j] = np.interp(t, ref[:, 0], ref[:, 1 + j])
    return r


VARIANTS = (('nominal', None, True), ('fit as is', None, False),
            ('no friction', dict(motor_w=np.zeros(4), joint_w=np.zeros(2), offset=np.zeros(4)), False))


def replay(sim, which=(), variants=VARIANTS, params=None, verbose=True, logs=None):
    """params(label, p): optional hook to change a variant's Params."""
    roll = jax.jit(sim.rollout)
    results = {}
    for test, logp, refp in slow_tests(sim.arm.name, logs):
        if which and test not in which:
            continue
        log = load_log(logp)
        ref = np.loadtxt(refp)
        refs = references(log, ref)
        k0 = int(SETTLE / 0.002)
        row = {}
        for label, scale, corr in variants:
            p = sim.params(fric_scale=scale, corrections=corr)
            if params is not None:
                p = params(label, p)
            k1 = int(1.0 / 0.002)              # the logged standstill: first second, averaged (count noise)
            s = sim.init(p, jnp.asarray(log['q'][:k1].mean(0)), jnp.asarray(log['tau'][:k1].mean(0)), hold=True)
            t0 = time.time()
            _, out = roll(p, s, jnp.asarray(refs))
            q, tau = np.asarray(out['q']), np.asarray(out['tau'])
            n = min(len(q), len(log['q']))
            dt = lp(tau[:n, :4]) - lp(log['tau'][:n, :4])
            e_sim = refs[:n, :4] - q[:n, :4]
            e_log = refs[:n, :4] - log['q'][:n, :4]
            de = lp(e_sim) - lp(e_log)
            row[label] = dict(tau_rms=np.sqrt((dt[k0:] ** 2).mean(0)).tolist(),
                              err_rms_mrad=(1e3 * np.sqrt((de[k0:] ** 2).mean(0))).tolist(),
                              seconds=time.time() - t0)
        row['log'] = dict(tau_rms_about_mean=np.std(lp(log['tau'][k0:, :4]), axis=0).tolist(),
                          err_rms_mrad=(1e3 * np.sqrt((lp(refs[k0:, :4] - log['q'][k0:, :4]) ** 2).mean(0))).tolist(),
                          duration=float(log['t'][-1] - log['t'][0]))
        results[test] = row
        if not verbose:
            continue
        c, a, f = row['nominal'], row['fit as is'], row['no friction']
        print('%-5s %3.0f s | torque gap J1-J4 (N m): nominal %s  fit %s  none %s | error gap (mrad): nominal %s  none %s'
              % (test, row['log']['duration'], np.round(c['tau_rms'], 2), np.round(a['tau_rms'], 2), np.round(f['tau_rms'], 2),
                 np.round(c['err_rms_mrad'], 2), np.round(f['err_rms_mrad'], 2)), flush=True)
    return results


NOFRIC = dict(motor_w=np.zeros(4), joint_w=np.zeros(2), offset=np.zeros(4))


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tests', nargs='*')
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--logs', help='folder of the slow-test logs (default arms/<arm>/logs)')
    ap.add_argument('--elastic', action='store_true')
    ap.add_argument('--stock', action='store_true')
    a = ap.parse_args()
    which = set(a.tests)
    results = replay(Sim(a.arm, elastic=a.elastic), which, logs=a.logs)
    if not results:
        sys.exit('no slow-test logs in %s' % (a.logs or os.path.join('arms', a.arm, 'logs')))
    keys = ('nominal', 'fit as is', 'no friction')
    if a.stock:
        from wam_sim import mjcf
        st = replay(Sim(a.arm, xml=mjcf.build(a.arm, unit=1.0, meshes=False, stock=True), unit=1.0), which,
                    variants=(('stock', NOFRIC, False),), verbose=False, logs=a.logs)
        for t in results:
            results[t]['stock'] = st[t]['stock']
        keys = ('stock',) + keys
    print('median over tests, torque gap J1-J4 (N m): ' + '  '.join(
        '%s %s' % (k, np.round(np.median([results[t][k]['tau_rms'] for t in results], axis=0), 2)) for k in keys))
    print('median over tests, error gap J1-J4 (mrad): ' + '  '.join(
        '%s %s' % (k, np.round(np.median([results[t][k]['err_rms_mrad'] for t in results], axis=0), 2)) for k in keys))
    out = os.path.join(os.environ.get('WAM_SIM_OUT') or os.path.join(ROOT, 'experiments', 'out'), a.arm)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'replay_slow%s%s.json' % ('_elastic' if a.elastic else '', '_stock' if a.stock else '')), 'w') as fh:
        json.dump(results, fh, indent=1)


if __name__ == '__main__':
    main()
