"""Shared by the experiment scripts: where an arm's trajectory files go, and how they are written
and read.

A trajectory file is what robot/wam_excitation plays with --trajectory: one row per sample,
t q1-qN dq1-dqN (N = 4, or 7 on a 7-DOF arm), at a fixed rate; the program interpolates. Beside
each FILE.txt the generators write FILE.json: what the file is (joint or axis, the pose it moves
about, its parts) for the check and the analyses.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, ROOT)

# The program's limits on a file (robot/wam_excitation.cpp: FourierTrajectory bounds, MAX_FILE_SPEED)
LOWER = np.array([-2.4, -1.8, -2.5, -0.8, -0.5, -0.5, -0.5])
UPPER = np.array([2.4, 1.8, 2.5, 3.0, 0.5, 0.5, 0.5])
MAX_SPEED = np.array([1.0] * 4 + [2.0] * 3)          # rad/s
MAX_LAG = 0.1                                         # rad: the program stops if a joint lags this much

# The pose the friction tests and the chirps move about (J1-J4 vertical-plane arm, wrist at zero),
# and the same with J2 off its lower bound for the axes that move J2.
POSE = np.array([1.568, -1.572, -1.568, 1.575, 0.0, 0.0, 0.0])
POSE_J2 = np.array([1.568, -1.45, -1.568, 1.575, 0.0, 0.0, 0.0])


# The built-in excitation of robot/wam_excitation.cpp (FourierTrajectory, J1-J4): 5 harmonics of
# 0.314 rad/s, J4 scaled by 0.8. Kept equal to the program's table by tests/test_experiments.py.
EXC_W = 0.314 * np.arange(1, 6)
EXC_PERIOD = 2 * np.pi / 0.314
EXC_A = np.array([[-0.22453075, -0.06509415, 0.0084825, 0.7463596, 0.04482256],
                  [0.15292831, 0.17945343, 0.13698774, 0.15005761, 0.40428706],
                  [-0.06912397, 0.64039236, 0.41406122, -0.05345818, 0.46419411],
                  [0.27601025, 0.55370932, 0.065848, 0.04071695, 0.41272949]])
EXC_B = np.array([[0.09974301, -0.09950086, 0.77226083, -0.28470714, 0.06468834],
                  [0.0187677, -0.05244391, -0.40604485, 0.43133299, -0.57178278],
                  [-0.12185623, 0.51881781, 0.27173848, 0.15961459, -0.29374854],
                  [0.2251367, -0.29917266, 0.09730888, 0.24762081, 0.07477825]])
EXC_Q0 = np.array([-0.24181945, 0.03114698, -0.08510632, 1.54641938])
EXC_FACTOR = np.array([1.0, 1.0, 1.0, 0.8])


def builtin_excitation(s):
    """J1-J4 angles and velocities (n, 4) of the built-in excitation at times s (s)."""
    ws = np.multiply.outer(np.atleast_1d(s), EXC_W)
    q = EXC_Q0 + (np.sin(ws) / EXC_W) @ EXC_A.T - (np.cos(ws) / EXC_W) @ EXC_B.T
    dq = np.cos(ws) @ EXC_A.T + np.sin(ws) @ EXC_B.T
    return q * EXC_FACTOR, dq * EXC_FACTOR


def out_dir(arm):
    """The arm's generated files: experiments/out/<arm> (WAM_SIM_OUT moves experiments/out)."""
    d = os.path.join(os.environ.get('WAM_SIM_OUT', os.path.join(HERE, 'out')), arm)
    os.makedirs(d, exist_ok=True)
    return d


def full(q, dof):
    """A pose of J1-J4 or J1-J7 as one of the arm's dof joints: joints it does not give are at zero."""
    out = np.zeros(dof)
    q = np.asarray(q, float)[:dof]
    out[:len(q)] = q
    return out


def pad(q, dof):
    """Angles (n, 4 or 7) as (n, dof), joints not given at zero."""
    return np.concatenate([q, np.zeros((len(q), dof - q.shape[1]))], 1) if q.shape[1] < dof else q


def references(path, dof):
    """(t, refs (n, dof), meta) at 500 Hz, as the program plays the file: it interpolates, and joints the
    file does not give hold still (the file's "centre"; the wrist at zero)."""
    t, q, meta = read(path)
    if q.shape[1] > dof:
        raise SystemExit('%s moves %d joints; this arm has %d' % (path, q.shape[1], dof))
    refs = np.tile(full(meta.get('centre', POSE), dof), (len(t), 1))
    refs[:, :q.shape[1]] = q
    if t[1] - t[0] > 0.0021:                               # a file at 100 Hz: the program interpolates to 500 Hz
        t5 = np.arange(0.0, t[-1] + 1e-9, 0.002)
        refs = np.stack([np.interp(t5, t, refs[:, j]) for j in range(dof)], 1)
        t = t5
    return t, refs, meta


def need_wrist(arm, what):
    """Stop with a plain message if the arm (wam_sim.arm.Arm) has no wrist."""
    if arm.dof < 7:
        raise SystemExit('%s needs a 7-DOF arm; %s has %d joints. Nothing to do here.' % (what, arm.name, arm.dof))


def has_sensor(arm):
    """Whether the arm has the wrist's force/torque sensor: arm.json "sensor", else whether it has an ft.json."""
    return bool(arm.spec.get('sensor', os.path.exists(os.path.join(arm.dir, 'ft.json'))))


def save(arm, changes, script, logs=()):
    """Write values into the arm's arm.json (before and after are printed, the old file is kept)."""
    from wam_sim.cli import write_arm
    write_arm(arm.dir, changes, ', '.join([script] + [os.path.basename(x) for x in logs]))


# The grid the chirp analyses (--fit) search for one joint's spring and damping
SPRINGS = np.geomspace(500.0, 64000.0, 8)                # N m/rad
DAMPINGS = (0.05, 0.15, 0.4, 1.0)                        # of critical


def save_drive(arm, j, best, rigid, script):
    """Write joint j's (0-3) spring and damping, best = (distance, stiffness, damping ratio), into arm.json,
    unless the fit says nothing: not clearly closer to the log than a rigid arm (at distance `rigid`), or at the
    end of the grid."""
    d, K, z = best
    if not d < 0.8 * rigid:                                # a real spring brings it a lot closer
        print('nothing written: the closest spring (%.3f) is no clear gain over a rigid drive (%.3f)' % (d, rigid))
        return
    if K <= SPRINGS[0] * 1.01 or K >= SPRINGS[-1] * 0.99:
        print('nothing written: %.0f N m/rad is the end of the range tried, not a measurement' % K)
        return
    from_drive = arm.drive or {}
    Ks = [float(x) for x in arm.spec.get('stiffness', from_drive.get('stiffness', arm.stiffness))]
    zs = np.array(arm.spec.get('damping_ratio', from_drive.get('damping_ratio', arm.damping_ratio)), float)
    zs = [float(x) for x in np.broadcast_to(zs, (4,))]
    Ks[j], zs[j] = round(float(K), 0), float(z)
    changes = dict(stiffness=Ks, damping_ratio=zs)
    if arm.spec.get('ranges'):                             # randomize() draws this joint's drive about the value now
        from wam_sim.sim import ELASTIC_RANGES
        have = dict(ELASTIC_RANGES, **from_drive.get('ranges', {}))
        have.update(arm.spec['ranges'])
        both = {}
        for key, v, k in (('stiffness', Ks[j], 2 ** 0.5), ('damping_ratio', zs[j], 1.6)):      # half a step of the grid
            lo, hi = ([float(x) for x in np.broadcast_to(np.array(b, float), (4,))] for b in have[key])
            lo[j], hi[j] = float('%.3g' % (v / k)), float('%.3g' % (v * k))
            both[key] = [lo, hi]
        changes['ranges'] = dict(arm.spec['ranges'], **both)
    was = arm.spec.get('sources', {}).get('stiffness', '').split(';')[0]     # the joints measured by now
    known = sorted({'J%d' % (j + 1)} | set(re.findall(r'J[1-4]', was)))
    rest = [k for k in ('J1', 'J2', 'J3', 'J4') if k not in known]
    save(arm, changes, '%s %s%s' % (script, ' '.join(known), '; not measured: ' + ' '.join(rest) if rest else ''))


def write(path, t, q, dq, head, meta, fmt_t='%.3f', fmt_q='%.7f'):
    """FILE.txt (t q dq) and FILE.json (meta). Checks the program's bounds and speed limits."""
    n = q.shape[1]
    assert (q >= LOWER[:n] + 0.05).all() and (q <= UPPER[:n] - 0.05).all(), '%s: within 0.05 rad of the bounds' % path
    speed = np.abs(np.diff(q, axis=0)).max(0) / np.diff(t).min()
    assert (speed <= 0.9 * MAX_SPEED[:n]).all(), '%s: too fast for the program (%s rad/s)' % (path, speed.round(2))
    with open(path, 'w') as f:
        f.write('# %s; t q1-q%d dq1-dq%d\n' % (head, n, n))
        for i in range(len(t)):
            f.write('%s %s %s\n' % (fmt_t % t[i], ' '.join(fmt_q % v for v in q[i]), ' '.join(fmt_q % v for v in dq[i])))
    json.dump(meta, open(path[:-4] + '.json', 'w'), indent=0)


def read(path):
    """(t, q, meta) of a trajectory file."""
    a = np.loadtxt(path)
    n = (a.shape[1] - 1) // 2
    meta = json.load(open(path[:-4] + '.json')) if os.path.exists(path[:-4] + '.json') else {}
    return a[:, 0], a[:, 1:1 + n], meta


def load_log(path):
    """A log of robot/wam_excitation --trajectory: t, q, dq, tau of every joint (cached as .npz)."""
    from wam_sim.logs import load_log as _load
    return _load(path)
