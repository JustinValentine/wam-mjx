"""Arm logs: the text logs robot/wam_excitation writes (t q1-qN dq1-dqN tau1-tauN, or t q1-q4
tau1-tau4 for the built-in excitation), read once and cached as .npz in ~/.cache/wam_sim.

A file run with --ft has ten more columns: the wrist sensor's force (3, N), torque (3, N m) and
accelerometer (3, m/s^2), in the sensor's axes, and a flag, 1 on the cycles with a new reading."""
import glob
import hashlib
import os

import numpy as np

from .arm import ARMS, ROOT

CACHE = os.environ.get('WAM_SIM_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'wam_sim'))
OUT = os.environ.get('WAM_SIM_OUT', os.path.join(ROOT, 'experiments', 'out'))     # generated trajectories


def load_log(path):
    """dict(t, q, dq, tau) of a --trajectory log (all joints); with --ft also ft_f, ft_t, ft_a, ft_new."""
    os.makedirs(CACHE, exist_ok=True)
    where = hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:8]              # two arms' logs may share a name
    key = os.path.join(CACHE, '%s_%s_%d.npz' % (os.path.basename(path), where, os.path.getsize(path)))
    if os.path.exists(key) and os.path.getmtime(key) > os.path.getmtime(path):
        return dict(np.load(key))
    a = np.loadtxt(path)
    ft = (a.shape[1] - 1) % 3 != 0                       # 3 N columns, or 3 N + 10 with the sensor
    n = (a.shape[1] - 1 - 10 * ft) // 3
    out = dict(t=a[:, 0], q=a[:, 1:1 + n], dq=a[:, 1 + n:1 + 2 * n], tau=a[:, 1 + 2 * n:1 + 3 * n])
    if ft:
        k = 1 + 3 * n
        out.update(ft_f=a[:, k:k + 3], ft_t=a[:, k + 3:k + 6], ft_a=a[:, k + 6:k + 9], ft_new=a[:, k + 9])
    np.savez(key, **out)
    return out


def write_log(path, log):
    """Write a log in the program's format (t q dq tau, and the sensor's ten columns if log has ft_f)."""
    cols = [np.asarray(log['t'])[:, None], log['q'], log['dq'], log['tau']]
    if 'ft_f' in log:
        cols += [log['ft_f'], log['ft_t'], log['ft_a'], np.asarray(log.get('ft_new', np.ones(len(log['t']))))[:, None]]
    np.savetxt(path, np.concatenate([np.asarray(c, float) for c in cols], 1), fmt='%.9g')


def slow_tests(arm='slax', logs=None):
    """[(test, log path, trajectory path)] of the slow friction tests (experiments/make_slow_tests.py):
    every log in `logs` (default arms/<arm>/logs) whose name holds slow_<axis>_<A|B>, paired with the
    file it played, experiments/out/<arm>/slow_<axis>_<A|B>.txt."""
    logs = logs or os.path.join(ARMS, arm, 'logs')
    out = []
    for f in sorted(glob.glob(os.path.join(logs, '*slow_*.dat'))):
        parts = os.path.basename(f).split('slow_', 1)[1].split('_')
        test = '_'.join(parts[:2])                        # e.g. j1_A
        ref = os.path.join(OUT, arm, 'slow_%s.txt' % test)
        if not os.path.exists(ref):
            raise FileNotFoundError('%s: run experiments/make_slow_tests.py --arm %s first' % (ref, arm))
        out.append((test, f, ref))
    return out
