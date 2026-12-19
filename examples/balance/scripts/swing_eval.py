"""Swing-up and balance, or balance only, on random elastic arms, with what the arm would see and do.

    python examples/balance/scripts/swing_eval.py --sense force                     # the force-sensor swing-up
    python examples/balance/scripts/swing_eval.py --sense force --arms 16 --seed 2 --seconds 40
    python examples/balance/scripts/swing_eval.py --sense force --balance           # balance only
    python examples/balance/scripts/swing_eval.py --sense force ft_scale=0.03 le_scale=1.05   # any Config field
    python examples/balance/scripts/swing_eval.py --sense force --band-limited      # the balance law rolled off above 2 Hz

--sense force uses balance.force_swingup() (gripper off, 0.6 m pole, 0.5 kg at the top);
--sense camera the stereo camera with the same pole. --mount: bare (gripper off, the default) or
gripper. Prints how many arms end upright, when each caught the pole, torques against the limits
(control signal, the wrist's total, motors 2 and 3 of the J2/J3 differential), hand travel, joint
speeds and the nearest joint stop, and while balancing the tilt, the estimate's error, the hand's
distance from home, and how much of what the balance law asks of the arm lies above 4 Hz.
"""
import argparse
import dataclasses
import os
import sys
import time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--balance', action='store_true', help='start upright: balance only')
ap.add_argument('--sense', default='force', choices=('force', 'camera'))
ap.add_argument('--mount', default='bare', choices=('bare', 'gripper'))
ap.add_argument('--top', type=float, default=0.5, help='kg at the top of the pole')
ap.add_argument('--len', type=float, default=0.6, help='pole length, m')
ap.add_argument('--arms', type=int, default=8)
ap.add_argument('--seconds', type=float, default=25.0)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--rigid', action='store_true', help='rigid drive instead of the elastic one')
ap.add_argument('--band-limited', action='store_true', help='balance.band_limited(): the command rolled off above 2 Hz')
ap.add_argument('--save', help='write the logs to this .npz')
ap.add_argument('over', nargs='*', help='Config overrides, name=value (booleans 0/1)')
a = ap.parse_args()
os.environ['WAM_POLE_MOUNT'] = a.mount                  # read when model.py is imported

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import jax  # noqa: E402
import numpy as np  # noqa: E402

from balance import Config, Runner, band_limited, force_swingup  # noqa: E402
import model  # noqa: E402
from wam_sim import controller  # noqa: E402
from wam_sim.arm import RANGES  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=220)
fields = {f.name: f for f in dataclasses.fields(Config)}
over = {}
for o in a.over:
    k, v = o.split('=')
    d = fields[k].default
    over[k] = (v == '1') if isinstance(d, bool) else v if isinstance(d, str) else type(d)(float(v))
pole = dict(pole_len=a.len, pole_top=a.top, pole_tube=0.08, pole_marker=0.0)
if a.band_limited:
    over = dict(dict(s_jerk=band_limited().s_jerk, s_snap=band_limited().s_snap), **over)
if a.sense == 'force' and not a.balance:
    cfg = force_swingup(**pole, **over)
elif a.sense == 'force':
    cfg = dataclasses.replace(Config(), swing_up=False, sense='force', latency_ms=2, hold_s=0.5, drop=0.0, **pole, **over)
else:
    cfg = dataclasses.replace(Config(), swing_up=not a.balance, **pole, **over)

B, SEC = a.arms, a.seconds
t0 = time.time()
r = Runner(cfg, keys=jax.random.split(jax.random.PRNGKey(a.seed), B), elastic=not a.rigid, seed=a.seed)
res, lg = r.run(SEC, seed=a.seed, chunk_s=5.0, decimate=5, keep=('mag', 'mode', 'q', 'u', 'pivot', 'pref', 'failed', 'qd', 'tilt', 'est'))
lg = {k: np.asarray(v) for k, v in lg.items()}
ctrl = r.sim.params().ctrl
grav = jax.jit(jax.vmap(jax.vmap(lambda q: controller.gravity(ctrl, q))))
ULIM = np.asarray(ctrl.u_limit)
TMinv = np.linalg.inv(r.sim.arm.TM)

mag, mode, q, u = np.degrees(lg['mag']), lg['mode'], lg['q'], lg['u']
n = mag.shape[1]
t = np.arange(n) * SEC / n
sane = np.isfinite(mag).all(1) & np.isfinite(u).all((1, 2))
up_end = (np.nan_to_num(mag[:, -int(3 / SEC * n):], nan=180) < 5).all(1) & sane
# when each arm caught the pole for good (mode 1 = balancing to the end)
t_up = np.array([(t[n - 1 - np.argmax(md[::-1] != 1)] if (md != 1).any() else 0.0) if md[-1] == 1 else np.nan for md in mode])
tau = np.nan_to_num(u + np.asarray(grav(np.nan_to_num(q))))
un = np.nan_to_num(u)
mot = np.abs((tau[..., :4] @ TMinv)[..., 1:3]).max(-1)      # motors 2 and 3, N m at the motor
sw = (np.arange(n)[None] <= np.where(np.isnan(t_up), n, t_up / SEC * n + 100)[:, None]) & sane[:, None]
exc = np.nan_to_num(np.linalg.norm(lg['pivot'][..., :2] - lg['pivot'][:, :1, :2], axis=-1))
marg = np.where(sane[:, None], np.minimum(np.nan_to_num(q) - RANGES[:, 0], RANGES[:, 1] - np.nan_to_num(q)).min(-1), np.inf)
err = np.degrees(np.linalg.norm(np.nan_to_num(lg['est'] - lg['tilt']), axis=-1))

print('%s, %s, mount %s, pole %.2f m with %.2f kg at the top (%.2f kg in all, l_e %.2f m), %d %s arms %s(%.0f s wall)' % (
    'balance only' if a.balance else 'swing-up and balance', a.sense, model.MOUNT, a.len, a.top, r.pp['m'], r.pp['le'],
    B, 'rigid' if a.rigid else 'elastic', ' '.join(a.over) + ' ' if a.over else '', time.time() - t0))
print('   upright for the last 3 s on %d of %d (simulation diverged on %d)%s' % (
    up_end.sum(), B, (~sane).sum(), '' if a.balance else '; caught for good at %s s' % np.round(np.sort(t_up), 1)))
if not a.balance:
    print('   swing-up and catch: control torque / limit J1-J7 %s; wrist total torque J5-J7 %s N m; motors 2/3 peak %.2f N m '
          '(median arm %.2f; keep under 1.05); hand travel %.2f m; joint speed peak %s rad/s; nearest joint stop %.2f rad' % (
              np.round(np.where(sw[..., None], np.abs(un), 0).max((0, 1)) / ULIM, 2),
              np.round(np.where(sw[..., None], np.abs(tau), 0).max((0, 1))[4:], 2), np.where(sw, mot, 0).max(),
              np.median(np.where(sw, mot, 0).max(1)), np.where(sw, exc, 0).max(),
              np.round(np.where(sw[..., None], np.abs(np.nan_to_num(lg['qd'][..., :7])), 0).max((0, 1)), 1), marg.min()))
bal = (~sw if not a.balance else (t[None] > cfg.hold_s + 1.0) & np.ones((B, 1), bool)) & up_end[:, None]
if up_end.any():
    print('   balancing: tilt rms %.2f deg (worst arm %.2f); estimate error rms %.2f deg; hand from home rms %.0f mm; '
          'control torque / limit %s; wrist total %s N m; motors 2/3 peak %.2f' % (
              np.sqrt((mag[bal] ** 2).mean()), max(np.sqrt((mag[i][bal[i]] ** 2).mean()) for i in range(B) if bal[i].any()),
              np.sqrt((err[bal] ** 2).mean()), 1e3 * np.sqrt((exc[bal] ** 2).mean()),
              np.round(np.where(bal[..., None], np.abs(un), 0).max((0, 1)) / ULIM, 2),
              np.round(np.where(bal[..., None], np.abs(tau), 0).max((0, 1))[4:], 2), np.where(bal, mot, 0).max()), flush=True)
    # by frequency, over the last 6 s: the hand acceleration the balance law commands, and the control torque
    m = int(6.0 / SEC * n)
    dt = SEC / n
    fr = np.fft.rfftfreq(m, dt)

    def split(x):                                   # x (arms, m, k) -> rms above 4 Hz (k,), share of the power above 4 Hz
        P = np.abs(np.fft.rfft(x - x.mean(1, keepdims=True), axis=1)) ** 2
        P = P[:, fr > 0.2].sum((0, 1)), P[:, fr >= 4.0].sum((0, 1))
        return np.sqrt(2 * P[1] / m ** 2 / len(x)), P[1].sum() / P[0].sum()
    acc = np.gradient(np.gradient(np.nan_to_num(lg['pref'][up_end, -m:]), dt, axis=1), dt, axis=1)
    a_hi, a_share = split(acc)
    u_hi, _ = split(un[up_end, -m:, :4])
    print('   above 4 Hz while balancing: commanded hand acceleration %.2f m/s^2 rms, %.0f %% of its power; control torque '
          'J1-J4 %s N m rms' % (np.sqrt((a_hi ** 2).sum()), 100 * a_share, np.round(u_hi, 2)), flush=True)
if a.save:
    np.savez(a.save, **dict(lg, t=t))
