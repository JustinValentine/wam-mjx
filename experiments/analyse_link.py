"""A chirp seen from the link side: how the tool moves against how the motors move.

    python experiments/analyse_link.py [--arm slax] LOG chirp_j1_lo [--fit [--write]]

LOG: a chirp's log made with wam_excitation --ft. The encoders are on the motors, so by themselves
they cannot say where a drive gives. The wrist's force sensor and its accelerometer ride on the
last link: the ratio of what they measure to what the encoders predict for a rigid arm is 1 while
the drive is stiff and peaks where the links swing on the drive's spring. That frequency gives the
stiffness, the height of the peak the damping, with no torque unit or friction model in between.

Printed, 1-30 Hz: the ratio by the sensor's force (the tool's mass makes it the better
accelerometer here) and by its accelerometer, next to the same from the rigid and the elastic
simulator. Each is scaled to 1 over 1-2 Hz, and taken as a size over the three axes, so the
sensor's scale and axes need not be known.
--fit: the elastic simulator replays the file over a grid of this joint's stiffness and damping
ratio; the closest by the force ratio is the estimate. --write puts it in the arm's arm.json
("stiffness", "damping_ratio"), unless a rigid drive is as close.
Without a force sensor use analyse_chirp.py, which needs only the motors' side.
"""
import argparse
import os
import sys

import numpy as np
import scipy.signal as ss

from common import DAMPINGS, SPRINGS, load_log, out_dir, pad, read, save_drive

FS = 500.0
G = 9.81


def predicted(arm, q):
    """What a rigid arm's accelerometer at DH frame 7 would read (n, 3; tool axes, acceleration less
    gravity) for the encoder angles q (n, dof)."""
    import mujoco
    from wam_sim import mjcf
    m = mujoco.MjModel.from_xml_string(mjcf.build(arm, meshes=False))
    d = mujoco.MjData(m)
    b = m.body('tool').id
    pos, rot = np.zeros((len(q), 3)), np.zeros((len(q), 3, 3))
    for i in range(len(q)):
        d.qpos[:] = q[i]
        mujoco.mj_kinematics(m, d)
        pos[i], rot[i] = d.xpos[b], d.xmat[b].reshape(3, 3)
    acc = np.zeros_like(pos)
    acc[1:-1] = (pos[2:] - 2 * pos[1:-1] + pos[:-2]) * FS ** 2
    acc[:, 2] += G
    return np.einsum('nji,nj->ni', rot, acc)


def ratio(arm, log, ref, t0, t1):
    """f, the force and accelerometer ratios (each scaled to 1 over 1-2 Hz), and the coherence of
    the reference with the force."""
    from wam_sim.arm import Arm
    q = pad(log['q'], Arm(arm).dof)
    k = slice(int(t0 * FS), int(t1 * FS))
    r = ss.detrend(ref[k])
    kw = dict(fs=FS, nperseg=2048, noverlap=1536)

    def size(x):                                           # |cross-spectrum with the reference|, over the three axes
        S = np.stack([ss.csd(r, ss.detrend(x[k, i]), **kw)[1] for i in range(3)])
        return np.linalg.norm(S, axis=0)
    f = ss.csd(r, r, **kw)[0]
    base = size(predicted(arm, q))
    low = (f >= 1.0) & (f < 2.0)
    out = []
    for x in (log['ft_f'], log['ft_a']):
        T = size(x) / base
        out.append(T / np.median(T[low]))
    coh = np.max([ss.coherence(r, ss.detrend(log['ft_f'][k, i]), **kw)[1] for i in range(3)], 0)
    return f, out[0], out[1], coh


def table(f, *cols):
    rows = []
    for lo in np.geomspace(1, 26, 14):
        m = (f >= lo) & (f < lo * 1.25)
        if m.any():
            rows.append([lo * 1.118] + [float(np.mean(c[m])) for c in cols])
    return np.array(rows)


def distance(a, b):
    """Mean |log ratio| of the force ratios of two tables, 1.5-26 Hz."""
    m = a[:, 0] > 1.5
    return float(np.mean(np.abs(np.log(a[m, 1] / b[m, 1]))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('log')
    ap.add_argument('name', help='the chirp file played, e.g. chirp_j1_lo')
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('--write', action='store_true', help='with --fit: write the estimate into the arm\'s arm.json')
    a = ap.parse_args()
    import jax.numpy as jnp
    from simulate import Player
    from wam_sim import mjcf
    out = out_dir(a.arm)
    name = a.name[:-4] if a.name.endswith('.txt') else a.name
    path = os.path.join(out, name + '.txt')
    _, ref, meta = read(path)
    j = meta['joint'] - 1
    log = load_log(a.log)
    if 'ft_f' not in log:
        sys.exit('%s has no force sensor columns. With a sensor: run the chirp with wam_excitation --ft. '
                 'Without one: python experiments/analyse_chirp.py --arm %s %s %s --fit' % (a.log, a.arm, a.log, name))
    tab = lambda L: table(*ratio(a.arm, L, ref[:, j], meta['t0'], meta['t1']))
    meas = tab(log)
    players = {m: Player(a.arm, elastic=m == 'elastic', ft=True) for m in ('rigid', 'elastic')}
    sims = {m: tab(pl.play(path)) for m, pl in players.items()}
    print('%s, J%d: tool motion / motion the encoders predict for a rigid arm (1 = rigid)' % (name, j + 1))
    print('    Hz     by force  by accelerometer   rigid sim   elastic sim    coh')
    for x, r, e in zip(meas, sims['rigid'], sims['elastic']):
        print('  %5.1f     %5.2f       %5.2f          %5.2f       %5.2f       %.2f' % (x[0], x[1], x[2], r[1], e[1], x[3]))
    print('distance of the log to the rigid sim %.2f, to the elastic sim %.2f (0 = the same)' % (
        distance(meas, sims['rigid']), distance(meas, sims['elastic'])))
    if not a.fit or j > 3:
        return
    pl = players['elastic']
    p0 = pl.sim.params()
    best = None
    for K in SPRINGS:
        for z in DAMPINGS:
            Ks = np.asarray(p0.stiffness).copy()
            Ks[j] = K
            zs = np.array(np.broadcast_to(pl.sim.arm.damping_ratio, (4,)), float)
            zs[j] = z
            Cd = mjcf.drive_damping(Ks, np.asarray(p0.armature[:4]), zs, np.asarray(pl.sim.arm.TM))
            L = pl.play(path, p0._replace(stiffness=jnp.asarray(Ks), damping=jnp.asarray(Cd)))
            d = distance(meas, tab(L)) if np.isfinite(L['q']).all() else np.inf
            print('   K %6.0f  zeta %.2f  distance %.3f' % (K, z, d), flush=True)
            if best is None or d < best[0]:
                best = (d, K, z)
    print('closest: stiffness %.0f N m/rad, damping ratio %.2f (distance %.3f)' % (best[1], best[2], best[0]))
    if a.write:
        save_drive(pl.sim.arm, j, best, distance(meas, sims['rigid']), 'analyse_link.py')


if __name__ == '__main__':
    main()
