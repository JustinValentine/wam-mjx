"""One joint's drive from a chirp run: the response from commanded torque to encoder angle, 1-30 Hz,
next to the simulator's on the same file, and the joint's spring and damping fitted by re-simulating.

    python experiments/analyse_chirp.py [--arm slax] LOG chirp_j1_hi [--fit [--write]]

LOG: the program's log of the run (t q dq tau, all joints, 500 Hz), or a simulated one
(out/<arm>/sim/*.npz). The simulator's own logs of the file are check.py's; they are made here if missing.

The reference is known, so the response is taken through it (S_r,tau / S_r,q): the loop's own
noise does not bias it. It is printed as the inertia the motor seems to carry, tau / (-w^2 q), over
the joint's inertia in the model. Even a rigid arm is not 1 at every frequency (the other joints
give under their own position loops, and friction adds its part), so the measure is the distance
to the simulated responses, not to 1. --fit: the elastic simulator replays the file over a grid of
this joint's stiffness and damping ratio; the closest response is the estimate. About 4 min a joint.
--write puts it in the arm's arm.json ("stiffness", "damping_ratio"), unless a rigid drive is as close.
"""
import argparse
import os

import numpy as np
import scipy.signal as ss

from common import DAMPINGS, SPRINGS, load_log, out_dir, read, save_drive

FS = 500.0


def load(path):
    if path.endswith('.npz'):
        z = np.load(path)
        return z['q'], z['tau']
    L = load_log(path)
    return L['q'], L['tau']


def response(q, tau, r, t0, t1):
    """f, Z = tau / q through the reference (complex, N m/rad commanded), coherence of r with q."""
    k = slice(int(t0 * FS), int(t1 * FS))
    q, tau, r = (ss.detrend(x[k]) for x in (q, tau, r))
    kw = dict(fs=FS, nperseg=2048, noverlap=1536)
    f, Srq = ss.csd(r, q, **kw)
    _, Srt = ss.csd(r, tau, **kw)
    _, coh = ss.coherence(r, q, **kw)
    return f, Srt / Srq, coh


def table(f, Z, coh, I):
    """(centre Hz, complex apparent inertia / I, coherence) in 14 bands, 1-30 Hz."""
    rows = []
    for lo in np.geomspace(1, 26, 14):
        m = (f >= lo) & (f < lo * 1.25)
        if m.any():
            rows.append((lo * 1.118, (Z[m] / -(2 * np.pi * f[m]) ** 2).mean() / I, coh[m].mean()))
    return rows


def distance(a, b):
    """Mean |log ratio| of two tables over 1.5-26 Hz where both are coherent."""
    d = [abs(np.log(x[1] / y[1])) for x, y in zip(a, b) if x[0] > 1.5 and min(x[2], y[2]) > 0.6]
    return float(np.mean(d)) if d else np.inf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('log')
    ap.add_argument('name', help='the chirp file played, e.g. chirp_j1_hi')
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('--write', action='store_true', help='with --fit: write the estimate into the arm\'s arm.json')
    a = ap.parse_args()
    from wam_sim.sim import unit_joints
    from wam_sim.arm import Arm
    out = out_dir(a.arm)
    name = a.name[:-4] if a.name.endswith('.txt') else a.name
    _, ref, meta = read(os.path.join(out, name + '.txt'))
    j = meta['joint'] - 1
    I = unit_joints(Arm(a.arm))[j] * meta['inertia']

    def tab(q, tau):
        n = min(len(q), len(ref))
        return table(*response(q[:n, j], tau[:n, j], ref[:n, j], meta['t0'], meta['t1']), I)
    meas = tab(*load(a.log))
    path = os.path.join(out, name + '.txt')
    made = os.path.join(out, 'sim', '%s_elastic.npz' % name)
    if not os.path.exists(made) or os.path.getmtime(made) < os.path.getmtime(path):      # none, or of an older file
        import check
        check.check(a.arm, [path])
    sims = {m: tab(*load(os.path.join(out, 'sim', '%s_%s.npz' % (name, m)))) for m in ('rigid', 'elastic')}
    print('%s, J%d: apparent inertia / model inertia (size, phase deg); coherence of the log' % (name, j + 1))
    print('    Hz      log             rigid sim       elastic sim     coh')
    for x, r, e in zip(meas, sims['rigid'], sims['elastic']):
        print('  %5.1f   %5.2f %5.0f     %5.2f %5.0f     %5.2f %5.0f     %.2f' % (
            x[0], abs(x[1]), np.degrees(np.angle(x[1])), abs(r[1]), np.degrees(np.angle(r[1])),
            abs(e[1]), np.degrees(np.angle(e[1])), x[2]))
    print('distance of the log to the rigid sim %.2f, to the elastic sim %.2f (0 = the same response)' % (
        distance(meas, sims['rigid']), distance(meas, sims['elastic'])))
    if not a.fit or j > 3:
        return
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    import check as C
    from wam_sim import mjcf
    from wam_sim.sim import Sim
    sim = Sim(a.arm, elastic=True)
    p0 = sim.params()
    roll = jax.jit(sim.rollout)
    best = None
    for K in SPRINGS:
        for z in DAMPINGS:
            Ks = np.asarray(p0.stiffness).copy()
            Ks[j] = K
            zs = np.array(np.broadcast_to(sim.arm.damping_ratio, (4,)), float)
            zs[j] = z
            Cd = mjcf.drive_damping(Ks, np.asarray(p0.armature[:4]), zs, np.asarray(sim.arm.TM))
            p = p0._replace(stiffness=jnp.asarray(Ks), damping=jnp.asarray(Cd))
            _, _, _, res = C.play(sim, roll, p, os.path.join(out, name + '.txt'))
            d = distance(meas, tab(res['q'], res['tau'])) if np.isfinite(res['q']).all() else np.inf
            print('   K %6.0f  zeta %.2f  distance %.3f' % (K, z, d), flush=True)
            if best is None or d < best[0]:
                best = (d, K, z)
    print('closest: stiffness %.0f N m/rad, damping ratio %.2f (distance %.3f)' % (best[1], best[2], best[0]))
    if a.write:
        save_drive(sim.arm, j, best, distance(meas, sims['rigid']), 'analyse_chirp.py')


if __name__ == '__main__':
    main()
