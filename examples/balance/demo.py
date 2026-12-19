"""The balancing demo with a path: the arm carries the balanced pole round a circle, through a figure of
eight and across in quick side moves, and takes two pushes on the way. The LQR is the same; it
regulates about the pendulum's own trajectory for the path (balance.Config.program).

    python examples/balance/demo.py [--arms 16] [--rigid-only]      writes out/demo.json
    python examples/balance/demo.py --long [--arms 16]              the one-minute routine: out/demo_long.json

The one-minute routine (--long, render.py --demo long) starts with the pole hanging below the hand
and swings it up, then runs the path with several pushes; one hard sideways push knocks the pole
down and the arm swings it up again. It needs the swing-up gimbal: the sideways axis a bearing
without stops (model.build(free_axis=True)).
"""
import argparse
import dataclasses
import json
import os
import sys

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from balance import Runner, Config  # noqa: E402

# (t0 after the release, cx, cy, R, wx, wy, phase): x is out from the base, y sideways, m about home
PROGRAM = ((2.0, 0.0, 0.0, 0.12, 2.5, 2.5, 0.0),            # circle, 0.4 Hz
           (11.0, 0.0, 0.0, 0.10, 1.6, 3.2, 0.0),           # figure of eight
           (19.0, 0.0, 0.16, 0.0, 0.0, 0.0, 0.0),           # side moves
           (21.2, 0.0, -0.16, 0.0, 0.0, 0.0, 0.0),
           (23.4, 0.0, 0.16, 0.0, 0.0, 0.0, 0.0),
           (25.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
SECONDS = 29.0
PUSHES = ((6.0, 0.08, 0.0), (15.0, 0.08, 2.2))              # (time, impulse N s, direction rad), at the pole top
PARTS = (('circle', 4.0, 11.0), ('eight', 13.0, 19.0), ('side moves', 19.0, 28.0))

# the one-minute routine. Times are on the routine clock: it starts once the first swing-up has caught
# the pole and it has settled, and it stops during the swing-up after the knock-down (Config.routine_clock)
LONG_PROGRAM = ((1.0, 0.0, 0.0, 0.12, 2.5, 2.5, 0.0),       # circle
                (10.0, 0.0, 0.0, 0.10, 1.6, 3.2, 0.0),      # figure of eight
                (18.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),       # still, for the pushes and the knock-down
                (31.0, 0.0, 0.16, 0.0, 0.0, 0.0, 0.0),      # side moves
                (33.2, 0.0, -0.16, 0.0, 0.0, 0.0, 0.0),
                (35.4, 0.0, 0.16, 0.0, 0.0, 0.0, 0.0),
                (37.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
LONG_PUSHES = ((5.0, 0.06, 0.5), (14.0, 0.06, 2.5), (20.0, 0.08, 0.0), (22.5, 0.10, 1.57),
               (25.0, 0.45, 1.57))                            # the last knocks it down, sideways
LONG_SECONDS = 62.0
LONG_LABELS = (('circle', 1.0, 10.0), ('figure of eight', 10.0, 18.0), ('pushes', 18.0, 25.0),
               ('', 25.0, 31.0), ('side moves', 31.0, 37.6))


def long_label(rclock, mode, seen_up):
    """The caption for a frame: from the routine clock, the mode and whether the pole has been up yet."""
    if mode == 0:
        return 'knocked down: swing-up' if seen_up else 'swing-up'
    for name, t0, t1 in LONG_LABELS:
        if t0 <= rclock < t1:
            return name
    return ''


def run_long(arms, elastic, seed=1, keep=('tilt', 'pref', 'mag', 'failed', 'mode', 'rclock'), **over):
    """The one-minute routine on nominal (arms=0) or random arms: returns the Runner, its logs and the time axis."""
    cfg = dataclasses.replace(Config(), program=LONG_PROGRAM, swing_up=True, recover=True, routine_clock=True, **over)
    keys = None if arms == 0 else jax.random.split(jax.random.PRNGKey(seed), arms)
    r = Runner(cfg, keys=keys, elastic=elastic, seed=seed)
    pu = np.zeros((r.B, len(LONG_PUSHES), 5))
    for i, (t, imp, ang) in enumerate(LONG_PUSHES):
        pu[:, i] = [cfg.hold_s + t, 0.02, imp / 0.02 * np.cos(ang), imp / 0.02 * np.sin(ang), 0.0]
    secs = LONG_SECONDS + cfg.hold_s
    res, logs = r.run(secs, pushes=pu, seed=seed, keep=keep, chunk_s=secs if arms == 0 else 2.0,
                      decimate=1 if arms == 0 else 5)
    L = {k: np.asarray(v) for k, v in logs.items()}
    n = L['mode'].shape[1]
    t = np.arange(n) * secs / n - cfg.hold_s
    return r, L, t


def long_summary(L, t):
    """Per arm: when the pole was caught after each swing-up, and whether it stood at the end."""
    out = []
    for b in range(L['mode'].shape[0]):
        m = L['mode'][b]
        ups = t[1:][np.diff(m) > 0]
        downs = t[1:][np.diff(m) < 0]
        out.append(dict(caught=[round(float(x), 2) for x in ups], lost=[round(float(x), 2) for x in downs],
                        up_at_end=bool(m[-1] == 1 and np.degrees(L['mag'][b][-1]) < 20),
                        up_share=float((m[t > 0] == 1).mean()),
                        routine_done=bool(L['rclock'][b][-1] >= LONG_PROGRAM[-1][0]) if 'rclock' in L else None))
    return out


def run(arms, elastic, seed=1, program=PROGRAM, pushes=PUSHES):
    cfg = dataclasses.replace(Config(), program=program)
    keys = None if arms == 0 else jax.random.split(jax.random.PRNGKey(seed), arms)
    r = Runner(cfg, keys=keys, elastic=elastic, seed=seed)
    pu = np.zeros((r.B, max(len(pushes), 1), 5))
    pu[:, :, 0] = 1e9
    for i, (t, imp, ang) in enumerate(pushes):
        pu[:, i] = [cfg.hold_s + t, 0.02, imp / 0.02 * np.cos(ang), imp / 0.02 * np.sin(ang), 0.0]
    res, logs = r.run(SECONDS, pushes=pu, seed=seed, keep=('tilt', 'pref', 'mag', 'failed', 'yref'))
    L = {k: np.asarray(v) for k, v in logs.items()}
    n = L['mag'].shape[1]
    t = np.arange(n) * SECONDS / n - cfg.hold_s
    up = ~L['failed'][:, -1]
    y = L['pref'] + r.le_c * L['tilt']
    err = np.linalg.norm(y - L['yref'], axis=2)
    out = dict(arms=int(r.B), balanced=int(up.sum()), max_lean_deg=float(np.degrees(L['mag'][up].max())) if up.any() else None,
               max_hand_m=float(np.abs(L['pref'][up]).max(0).max()) if up.any() else None, parts={})
    for name, t0, t1 in PARTS:
        k = (t >= t0) & (t < t1)
        if up.any():
            out['parts'][name] = dict(path_err_mm_rms=float(1e3 * np.sqrt((err[up][:, k] ** 2).mean())),
                                      lean_deg_rms=float(np.degrees(np.sqrt((L['mag'][up][:, k] ** 2).mean()))),
                                      hand_reach_m=np.abs(L['pref'][up][:, k]).max((0, 1)).round(3).tolist())
    return out


def show(name, s):
    print('%-22s balanced %d/%d; largest lean %.1f deg; hand to %.2f m' % (name, s['balanced'], s['arms'], s['max_lean_deg'] or 0, s['max_hand_m'] or 0))
    for k, v in s['parts'].items():
        print('    %-11s path error %.0f mm rms, lean %.1f deg rms, hand out/side to %s m' % (k, v['path_err_mm_rms'], v['lean_deg_rms'], v['hand_reach_m']), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', type=int, default=16)
    ap.add_argument('--rigid-only', action='store_true')
    ap.add_argument('--long', action='store_true', help='the one-minute routine with the swing-ups')
    a = ap.parse_args()
    if a.long:
        res = {}
        for el in ((False,) if a.rigid_only else (False, True)):
            for arms in (0, a.arms):
                name = '%s %s' % ('elastic' if el else 'rigid', 'nominal' if arms == 0 else '%d random' % arms)
                _, L, t = run_long(arms, el)
                res[name] = long_summary(L, t)
                ok = sum(x['up_at_end'] for x in res[name])
                first = [x['caught'][0] for x in res[name] if x['caught']]
                print('%-18s standing at the end %d/%d; first catch %s s; swing-ups per arm %s' % (
                    name, ok, len(res[name]), ('%.1f-%.1f' % (min(first), max(first))) if first else '-',
                    [len(x['caught']) for x in res[name]]), flush=True)
        os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
        json.dump(res, open(os.path.join(HERE, 'out', 'demo_long.json'), 'w'), indent=1)
        return
    res = {}
    for el in ((False,) if a.rigid_only else (False, True)):
        for arms in (0, a.arms):
            name = '%s %s' % ('elastic' if el else 'rigid', 'nominal' if arms == 0 else '%d random' % arms)
            res[name] = run(arms, el)
            show(name, res[name])
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, 'out', 'demo.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
