"""Evaluate the pole balancer on the nominal arm and on randomised arms, rigid and elastic.

    python evaluate.py                    # 1 nominal + 32 random arms x 60 s, rigid and elastic
    python evaluate.py --push --arms 16  # growing pushes on the pole top until it falls
    python evaluate.py --sweep            # camera latency, noise, drops, pivot friction, model error
    python evaluate.py --lengths 0.7 0.5 0.4   # shorter poles

Results: out/eval.json, out/push.json, out/sweep.json, out/short.json and a printed summary.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import jax  # noqa: E402

from balance import Config, Runner  # noqa: E402
import model  # noqa: E402

OUT = os.path.join(HERE, 'out')
JNAMES = ['J%d' % k for k in range(1, 8)]


def summary(res, r):
    fall = res['fall_time']
    bal = np.where(np.isfinite(fall), fall - r.cfg.hold_s, res['seconds'] - r.cfg.hold_s)
    ok = res['balanced']
    return dict(
        arms=int(len(fall)), balanced=int(ok.sum()), seconds=float(res['seconds'] - r.cfg.hold_s),
        balance_time_s=dict(median=float(np.median(bal)), min=float(bal.min())),
        tilt_rms_deg=dict(median=float(np.degrees(np.median(res['tilt_rms']))), max=float(np.degrees(res['tilt_rms'].max()))),
        tilt_max_deg=float(np.degrees(res['tilt_max'][ok].max())) if ok.any() else None,
        estimate_err_rms_deg=float(np.degrees(np.median(res['est_err_rms']))),
        hand_excursion_mm=dict(rms_median=float(1e3 * np.median(res['exc_rms'])), max=float(1e3 * res['exc_max'].max())),
        peak_joint_speed=dict(zip(JNAMES, np.round(res['peak_qd'].max(0), 2).tolist())),
        peak_u_over_limit=dict(zip(JNAMES, np.round(res['u_frac'].max(0), 2).tolist())),
        saturated_cycles=dict(zip(JNAMES, res['sat_cycles'].sum(0).astype(int).tolist())),
        joint_limit_cycles=int(res['limit_cycles'].sum()),
        pivot_friction_Nm=[float(x) for x in np.asarray(r.fric)],
        fall_times=[float(x) for x in fall[np.isfinite(fall)]])


def show(name, s):
    print('%-26s balanced %d/%d (%.0f s); min balance time %.1f s; tilt rms %.2f deg (worst arm %.2f), max %.1f deg; '
          'estimate err %.2f deg; hand rms %.0f mm, max %.0f mm' % (
              name, s['balanced'], s['arms'], s['seconds'], s['balance_time_s']['min'], s['tilt_rms_deg']['median'],
              s['tilt_rms_deg']['max'], s['tilt_max_deg'] or float('nan'), s['estimate_err_rms_deg'],
              s['hand_excursion_mm']['rms_median'], s['hand_excursion_mm']['max']))
    print('%-26s peak |qd| %s rad/s; peak |u|/limit %s; saturated cycles %s; joint-limit cycles %d' % (
        '', list(s['peak_joint_speed'].values()), list(s['peak_u_over_limit'].values()),
        list(s['saturated_cycles'].values()), s['joint_limit_cycles']), flush=True)


def run(cfg, arms, seconds, seed, nominal=False, elastic=False, pushes=None):
    keys = None if nominal else jax.random.split(jax.random.PRNGKey(seed), arms)
    r = Runner(cfg, keys=keys, elastic=elastic, seed=seed)
    t0 = time.time()
    res, logs = r.run(seconds, pushes=pushes, seed=seed, chunk_s=5.0, decimate=10)
    s = summary(res, r)
    s['wall_s'] = round(time.time() - t0, 1)
    return s, res, logs, r


def push_schedule(B, levels, t0, every, dur, seed, mode='any'):
    """Pushes at the pole top: impulse levels[i] (N s) at t0 + i * every; direction random
    ('any'), radial (out or in, at random) or sideways ('side', +-y)."""
    rng = np.random.default_rng(seed)
    P = np.zeros((B, len(levels), 5))
    for i, J in enumerate(levels):
        if mode == 'radial':
            a = rng.integers(0, 2, B) * np.pi
        elif mode == 'side':
            a = np.pi / 2 + rng.integers(0, 2, B) * np.pi
        else:
            a = rng.uniform(0, 2 * np.pi, B)
        P[:, i, 0] = t0 + i * every
        P[:, i, 1] = dur
        P[:, i, 2] = J / dur * np.cos(a)
        P[:, i, 3] = J / dur * np.sin(a)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', type=int, default=32)
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--push', action='store_true')
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--sweep-arms', type=int, default=8)
    ap.add_argument('--sweep-seconds', type=float, default=30.0)
    ap.add_argument('--rigid-only', action='store_true')
    ap.add_argument('--lengths', type=float, nargs='*', help='shorter poles: tube lengths to try, m')
    ap.add_argument('--only', help='sweep: JSON list of [param, value] to run, appended to out/sweep.json')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    base = Config()
    drives = [False] if a.rigid_only else [False, True]
    pp = model.pole_params()

    if a.push:
        levels = np.round(np.arange(0.04, 0.401, 0.02), 3)
        every, dur = 3.0, 0.02
        out = dict(levels_Ns=levels.tolist(), every_s=every, duration_s=dur,
                   rate_kick_rad_s_per_Ns=float(model.MARKERS[1] / pp['Ip']))
        for el in drives:
            for mode in ('radial', 'side'):
                P = push_schedule(a.arms, levels, 2.0, every, dur, a.seed, mode)
                s, res, logs, r = run(base, a.arms, 2.0 + every * len(levels), a.seed, elastic=el, pushes=P)
                fall = res['fall_time']
                idx = np.floor((fall - 2.0) / every).astype(int)            # the push that toppled it
                survived = np.where(np.isfinite(fall), idx - 1, len(levels) - 1)
                best = np.array([levels[i] if i >= 0 else 0.0 for i in survived])
                name = ('elastic' if el else 'rigid') + '_' + mode
                out[name] = dict(largest_recovered_Ns=best.tolist(), median=float(np.median(best)), min=float(best.min()),
                                 max=float(best.max()), peak_u_over_limit=s['peak_u_over_limit'],
                                 peak_joint_speed=s['peak_joint_speed'], hand_excursion_max_mm=s['hand_excursion_mm']['max'],
                                 joint_limit_cycles=s['joint_limit_cycles'])
                print('%-16s largest recovered push (N s at the top, 20 ms), %d arms: median %.3f, min %.3f, max %.3f '
                      '(tilt-rate kick %.1f rad/s per N s)' % (name, a.arms, np.median(best), best.min(), best.max(),
                                                               out['rate_kick_rad_s_per_Ns']))
                print('   peak |u|/limit %s, peak |qd| %s, hand max %.0f mm' % (
                    list(s['peak_u_over_limit'].values()), list(s['peak_joint_speed'].values()),
                    s['hand_excursion_mm']['max']), flush=True)
                json.dump(out, open(os.path.join(OUT, 'push.json'), 'w'), indent=1)
        return

    if a.lengths:
        rows = []
        for L in a.lengths:
            for el in [True] + ([False] if not a.rigid_only else []):
                cfg = Config(pole_len=L)
                s, _, _, _ = run(cfg, a.sweep_arms, a.sweep_seconds, a.seed, elastic=el)
                pl = model.pole_params(L)
                rows.append(dict(drive='elastic' if el else 'rigid', pole_len=L, le=pl['le'],
                                 unstable_pole_rad_s=float((9.81 / pl['le']) ** 0.5), **s))
                show('%s pole %.2f m (p %.1f rad/s)' % ('elastic' if el else 'rigid', L, (9.81 / pl['le']) ** 0.5), s)
                json.dump(rows, open(os.path.join(OUT, 'short.json'), 'w'), indent=1)
        return

    if a.sweep:
        path = os.path.join(OUT, 'sweep.json')
        rows = json.load(open(path)) if a.only and os.path.exists(path) else []
        cases = ([('latency_ms', v) for v in (0, 15, 30, 45, 60, 80, 100, 120, 150)]
                 + [('noise_scale', v) for v in (2, 4, 8, 11, 16, 32)]
                 + [('drop', v) for v in (0.3, 0.6, 0.8, 0.9)]
                 + [('friction', v) for v in (0.001, 0.005, 0.015, 0.03, 0.06, 0.1)]
                 + [('le_scale', v) for v in (0.8, 1.25)])
        only = None if a.only is None else json.loads(a.only)
        for el in [True] + ([False] if not a.rigid_only else []):
            for k, v in cases:
                if not el and k not in ('latency_ms', 'noise_scale'):
                    continue
                if only is not None and [k, v] not in only:
                    continue
                kw = {}
                if k == 'noise_scale':
                    kw = dict(noise=base.noise * v, noise_depth=base.noise_depth * v)
                elif k == 'friction':
                    kw = dict(friction=v, damping=model.DAMPING, fixed_pivot=True)
                else:
                    kw = {k: v}
                cfg = Config(**kw)
                s, _, _, _ = run(cfg, a.sweep_arms, a.sweep_seconds, a.seed, elastic=el)
                rows.append(dict(drive='elastic' if el else 'rigid', param=k, value=v, **s))
                show('%s %s=%g' % ('elastic' if el else 'rigid', k, v), s)
                json.dump(rows, open(path, 'w'), indent=1)
        return

    res = dict(config=base.__dict__, pole=pp)
    for el in drives:
        name = 'elastic' if el else 'rigid'
        s, _, _, _ = run(base, 1, a.seconds, a.seed, nominal=True, elastic=el)
        res[name + '_nominal'] = s
        show(name + ' nominal arm', s)
        s, _, _, _ = run(base, a.arms, a.seconds, a.seed, elastic=el)
        res[name + '_random'] = s
        show('%s %d random arms' % (name, a.arms), s)
        json.dump(res, open(os.path.join(OUT, 'eval.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
