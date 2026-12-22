"""The slow tour (make_tour.py): standing torque and friction over the workspace, apart.

    python experiments/analyse_tour.py [--arm slax] LOG [--file tour] [--write]
    python experiments/analyse_tour.py LOG --payload LOG2 --mass 0.5 --com 0 0 0.15 [--write]

LOG: the program's log of the tour. Every point of the path is passed twice at the same speed in
opposite directions, so for each joint that is moving there
    standing torque = (forward + backward) / 2      gravity, offsets, whatever depends on the pose
    friction        = (forward - backward) / 2      along the motion
Both are compared with the simulator's on the same file. Stretches where a joint has just turned
round (within 0.03 rad of travel) are left out for that joint.

Printed:
  standing torque  the error against the model, then what explains it: a scale on each joint's
                   gravity torque (a torque unit or mass error), an offset per joint, and a tilt of
                   the base shared by all joints (gravity's horizontal part, m/s^2). What these
                   leave is the last column. Then J1's error against J1's angle.
  friction         its level against the model's, and how it grows with the joint's load.
  --payload LOG2   the same tour with a known mass (--mass kg) at --com (m, from the middle of the
                   flange, z out of it): the extra standing torque over the mass's real torque is each joint's
                   torque unit (commanded / real). With --ft logs also what the force sensor weighs
                   beyond it, with and without the mass (from how its reading turns with the tool,
                   so its axes and zero need not be known). Keep the mass light and close: the
                   gravity compensation does not know it, the wrist sags under it, and the program
                   stops a run at 0.1 rad of lag. On slax 0.5 kg at 0.15 m passes and 1 kg does
                   not (check.py tour --payload KG X Y Z).

--write puts into arm.json:
  without --payload  "offset_add": what is there now plus the mean standing torque left on each of J1-J4
  with --payload     "torque_unit": one number for the arm, the joints weighted by the mass's torque on them
By hand (wam set NAME KEY VALUE): "base_tilt" if the tilt is real (it should repeat between sessions and
move when the base is moved); "joint_gain" if one joint's torque unit clearly differs from the arm's.
"""
import argparse
import os

import numpy as np

from common import full, out_dir, pad, read, save

NB = 1200            # bins along the path
TURN = 0.03          # rad of travel after a turn that is left out
G = 9.81


def split(log, meta, nb=NB):
    """Per bin of the path: q (nb, N), tau forward and backward (nb, N), and the sensor's force likewise."""
    t, P = log['t'], meta['period']
    out = {}
    for w in meta['passes']:
        m = (t >= w['t0']) & (t < w['t1'])
        s = (w['s0'] + w['rate'] * (t[m] - w['t0'])) % P
        k = np.minimum((s / P * nb).astype(int), nb - 1)
        cnt = np.maximum(np.bincount(k, minlength=nb), 1)[:, None]
        mean = lambda x: np.stack([np.bincount(k, x[m][:, j], minlength=nb) for j in range(x.shape[1])], 1) / cnt
        d = 'f' if w['direction'] > 0 else 'b'
        out['tau_' + d], out['q_' + d] = mean(log['tau']), mean(log['q'])
        out['q7_' + d] = mean(log['q_all'])
        if 'ft_f' in log:
            out['ft_' + d] = mean(log['ft_f'])
    out['q'] = 0.5 * (out['q_f'] + out['q_b'])
    out['q7'] = 0.5 * (out['q7_f'] + out['q7_b'])              # every joint as logged: the wrist sags under load
    out['stand'] = 0.5 * (out['tau_f'] + out['tau_b'])
    dq = np.gradient(out['q'], axis=0)
    out['sign'] = np.sign(dq)
    out['fric'] = 0.5 * (out['tau_f'] - out['tau_b']) * out['sign']
    # travel since, and until, the joint's nearest turn
    step = np.abs(dq)
    ok = np.zeros_like(out['q'], bool)
    for j in range(out['q'].shape[1]):
        turn = np.flatnonzero(np.diff(out['sign'][:, j]) != 0)
        if step[:, j].sum() < 0.2 or len(turn) == 0:
            ok[:, j] = step[:, j].sum() >= 0.2
            continue
        c = np.cumsum(step[:, j])
        dist = np.min(np.abs(c[:, None] - c[turn][None, :]), 1)
        ok[:, j] = dist > TURN
    out['ok'] = ok
    return out


def model_torques(arm, q, payload=None, real=False):
    """Gravity torque of the model along q (n, dof) in commanded units: level base, and per m/s^2 of
    sideways gravity along base x and y. real: the level one alone, in N m. With payload
    (kg, x, y, z): the payload's real torque instead (N m)."""
    import mujoco
    from wam_sim import mjcf
    from wam_sim.arm import Arm
    from wam_sim.sim import unit_joints

    def rest(m, g):
        d = mujoco.MjData(m)
        m.opt.gravity[:] = g
        out = np.zeros((len(q), n))
        for i in range(len(q)):
            d.qpos[:n], d.qvel[:], d.qacc[:] = q[i], 0, 0
            mujoco.mj_inverse(m, d)
            out[i] = d.qfrc_inverse[:n]
        return out
    n = Arm(arm).dof
    q = pad(q, n)
    m = mujoco.MjModel.from_xml_string(mjcf.build(arm, meshes=False, tilt=(0, 0)))
    if payload is not None:
        mp = mujoco.MjModel.from_xml_string(mjcf.build(arm, meshes=False, tilt=(0, 0), payload=payload))
        return rest(mp, (0, 0, -G)) - rest(m, (0, 0, -G))
    if real:
        return rest(m, (0, 0, -G))
    u = unit_joints(Arm(arm))
    return u * rest(m, (0, 0, -G)), u * rest(m, (1, 0, 0)), u * rest(m, (0, 1, 0))


def standing(arm, meas, sim):
    """Fit scale_j (g_j + gx Gx_j + gy Gy_j) + offset_j to the standing torque, less the model's own
    non-gravity part. Returns dict(scale, offset, tilt, before, after, moving)."""
    g, Gx, Gy = model_torques(arm, meas['q7'])
    n = meas['q'].shape[1]
    ok = meas['ok'] & sim['ok']
    moving = ok.mean(0) > 0.2
    y = meas['stand'] - (sim['stand'] - g[:, :n])                 # the arm's gravity torque and anything unmodelled
    scale, off, tilt = np.ones(n), np.zeros(n), np.zeros(2)
    has_g = np.array([moving[j] and g[ok[:, j], j].std() > 0.3 for j in range(n)])
    for _ in range(6):
        for j in np.flatnonzero(moving):                          # scale and offset, tilt held
            k = ok[:, j]
            base = g[k, j] + tilt[0] * Gx[k, j] + tilt[1] * Gy[k, j]
            if has_g[j]:
                scale[j], off[j] = np.linalg.lstsq(np.stack([base, np.ones(k.sum())], 1), y[k, j], rcond=None)[0]
            else:
                off[j] = (y[k, j] - base).mean()
        A, b = [], []
        for j in np.flatnonzero(moving):                          # tilt, the rest held
            k = ok[:, j]
            A.append(scale[j] * np.stack([Gx[k, j], Gy[k, j]], 1))
            b.append(y[k, j] - scale[j] * g[k, j] - off[j])
        tilt = np.linalg.lstsq(np.concatenate(A), np.concatenate(b), rcond=None)[0]
    rms = lambda e, j: float(np.sqrt((e[ok[:, j], j] ** 2).mean())) if moving[j] else np.nan
    before = np.array([rms(meas['stand'] - sim['stand'], j) for j in range(n)])
    fit = scale * (g[:, :n] + tilt[0] * Gx[:, :n] + tilt[1] * Gy[:, :n]) + off
    after = np.array([rms(y - fit, j) for j in range(n)])
    return dict(scale=np.where(has_g, scale, np.nan), offset=off, tilt=tilt, before=before, after=after, moving=moving,
                err=meas['stand'] - sim['stand'], ok=ok)


def friction(arm, meas, sim):
    """Per joint: friction level of the arm and the model (median, N m), and its slope against the
    joint's load (N m of friction per N m of gravity torque)."""
    g = model_torques(arm, meas['q7'])[0]
    n = meas['q'].shape[1]
    ok = meas['ok'] & sim['ok']
    rows = []
    for j in range(n):
        k = ok[:, j]
        if k.mean() < 0.2:
            rows.append([np.nan] * 4)
            continue
        slope = lambda f: float(np.polyfit(np.abs(g[k, j]), f[k, j], 1)[0]) if np.abs(g[k, j]).std() > 0.3 else np.nan
        rows.append([float(np.median(meas['fric'][k, j])), float(np.median(sim['fric'][k, j])), slope(meas['fric']), slope(sim['fric'])])
    return np.array(rows)


def sensor_weight(arm, sp):
    """What the force sensor weighs beyond it, kg, from how its reading turns with the tool: the
    standing force is fitted as M u + b, u = gravity in the tool frame, so neither the sensor's axes
    nor its zero need to be known. Returns the three singular values of M / g (equal on a true sensor)."""
    import mujoco
    from wam_sim import mjcf
    m = mujoco.MjModel.from_xml_string(mjcf.build(arm, meshes=False))
    d = mujoco.MjData(m)
    u = np.zeros((len(sp['q7']), 3))
    for i, q in enumerate(sp['q7']):
        d.qpos[:] = full(q, m.nq)
        mujoco.mj_kinematics(m, d)
        u[i] = d.xmat[m.body('tool').id].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
    F = 0.5 * (sp['ft_f'] + sp['ft_b'])
    X = np.linalg.lstsq(np.concatenate([u, np.ones((len(u), 1))], 1), F, rcond=None)[0]
    return np.linalg.svd(X[:3], compute_uv=False) / G


def payload_units(arm, bare, loaded, mass, com):
    """Torque unit per joint (commanded / real) from the extra standing torque under a known mass,
    its rms residual, and the rms of the mass's real torque on that joint. The wrist gives under
    the mass, so the arm's own gravity torque is taken at each run's logged wrist angles."""
    p = model_torques(arm, loaded['q7'], payload=(mass,) + tuple(com))
    p = p + model_torques(arm, loaded['q7'], real=True) - model_torques(arm, bare['q7'], real=True)
    n = bare['q'].shape[1]
    ok = bare['ok'] & loaded['ok']
    d = loaded['stand'] - bare['stand']
    out = []
    for j in range(n):
        k = ok[:, j]
        if k.mean() < 0.2 or np.sqrt((p[k, j] ** 2).mean()) < 0.1:
            out.append([np.nan, np.nan, np.nan])
            continue
        u = float(p[k, j] @ d[k, j] / (p[k, j] @ p[k, j]))
        out.append([u, float(np.sqrt(((d[k, j] - u * p[k, j]) ** 2).mean())), float(np.sqrt((p[k, j] ** 2).mean()))])
    res = dict(unit=np.array(out), sag=float(np.abs(loaded['q7'][:, 4:] - bare['q7'][:, 4:]).max(initial=0.0)))
    if 'ft_f' in bare and 'ft_f' in loaded:
        res['sensor'] = (sensor_weight(arm, bare), sensor_weight(arm, loaded))
    return res


def simulated(arm, path, ft=False):
    """The simulator's log of the file (kept beside it in sim/)."""
    from simulate import simulate
    from wam_sim.logs import load_log, write_log
    keep = os.path.join(os.path.dirname(path), 'sim', os.path.basename(path)[:-4] + ('_ft' if ft else '') + '.dat')
    if not os.path.exists(keep) or os.path.getmtime(keep) < os.path.getmtime(path):
        os.makedirs(os.path.dirname(keep), exist_ok=True)
        write_log(keep, simulate(arm, path, ft=ft))
    return load_log(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('log')
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--file', default=None, help='the tour file played (default tour, or tour_wrist for a 7-joint tour)')
    ap.add_argument('--payload', help='the log of the same tour with a known mass on the tool')
    ap.add_argument('--mass', type=float, help='kg')
    ap.add_argument('--com', type=float, nargs=3, help='where the mass is, m, from the middle of the flange, z out of it')
    ap.add_argument('--write', action='store_true', help='write the result into the arm\'s arm.json (see above)')
    a = ap.parse_args()
    from wam_sim.arm import Arm
    from wam_sim.logs import load_log
    from wam_sim.sim import unit_joints
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    out = out_dir(a.arm)
    log = load_log(a.log)
    path = a.file or 'tour'
    path = path if os.path.exists(path) else os.path.join(out, path if path.endswith('.txt') else path + '.txt')
    meta = read(path)[2]
    n = 7 if meta.get('wrist') else 4
    cut = lambda L: dict(L, q=L['q'][:, :n], tau=L['tau'][:, :n], q_all=L['q'])
    meas, sim = split(cut(log), meta), split(cut(simulated(a.arm, path)), meta)
    st = standing(a.arm, meas, sim)
    row = lambda v: ' '.join('%7s' % ('-' if np.isnan(x) else '%.2f' % x) for x in v)
    print('joint                               ' + ' '.join('%7s' % ('J%d' % (j + 1)) for j in range(n)))
    print('standing torque, error rms (N m)    ' + row(st['before']))
    print('  gravity scale                     ' + row(st['scale']))
    print('  offset (N m)                      ' + row(np.where(st['moving'], st['offset'], np.nan)))
    print('  left after scale, offset and tilt ' + row(st['after']))
    print('  base tilt (beyond arm.json\'s): gravity sideways %.3f %.3f m/s^2 (%.2f deg toward %.0f deg in the base frame)'
          % (st['tilt'][0], st['tilt'][1], np.degrees(np.hypot(*st['tilt']) / G), np.degrees(np.arctan2(st['tilt'][1], st['tilt'][0]))))
    k = st['ok'][:, 0]
    edges = np.linspace(meas['q'][k, 0].min(), meas['q'][k, 0].max(), 9)
    b = np.clip(np.digitize(meas['q'][k, 0], edges) - 1, 0, 7)
    print('  J1 error against J1 angle: at %s rad: %s N m' % (
        (0.5 * (edges[1:] + edges[:-1])).round(2), np.array([st['err'][k, 0][b == i].mean() if (b == i).any() else np.nan for i in range(8)]).round(2)))
    fr = friction(a.arm, meas, sim)
    print('friction, median (N m): arm         ' + row(fr[:, 0]))
    print('                        model       ' + row(fr[:, 1]))
    print('  per N m of load:      arm         ' + ' '.join('%7s' % ('-' if np.isnan(x) else '%.3f' % x) for x in fr[:, 2]))
    print('                        model       ' + ' '.join('%7s' % ('-' if np.isnan(x) else '%.3f' % x) for x in fr[:, 3]))
    if a.write and not a.payload:
        arm = Arm(a.arm)
        left = np.array([st['err'][st['ok'][:, j], j].mean() if st['moving'][j] else 0.0 for j in range(4)])
        changes = dict(offset_add=[round(float(x), 3) for x in arm.offset_add + left])
        if arm.spec.get('ranges'):                         # the arm is known now: draw its offsets about these values
            spread = np.maximum(0.1, st['after'][:4])
            mid = arm.offset[0] + changes['offset_add'][0]
            changes['ranges'] = dict(arm.spec['ranges'], j1_offset=[round(float(mid - spread[0]), 2), round(float(mid + spread[0]), 2)],
                                     offset=[[round(float(-x), 2) for x in spread[1:]], [round(float(x), 2) for x in spread[1:]]])
        save(arm, changes, 'analyse_tour.py', [a.log])
    if a.payload:
        if a.mass is None or a.com is None:
            raise SystemExit('--payload needs --mass and --com')
        loaded = split(cut(load_log(a.payload)), meta)
        res = payload_units(a.arm, meas, loaded, a.mass, a.com)
        print('payload %.3f kg at %s in the tool frame:' % (a.mass, a.com))
        print('  torque unit, commanded / real     ' + row(res['unit'][:, 0]))
        print('  in arm.json now                   ' + row(unit_joints(Arm(a.arm))[:n]))
        print('  left unexplained (N m rms)        ' + row(res['unit'][:, 1]))
        print('  the mass\'s torque (N m rms)        ' + row(res['unit'][:, 2]))
        k = ~np.isnan(res['unit'][:4, 0])
        w = res['unit'][:4, 2][k] ** 2
        one = float((res['unit'][:4, 0][k] * w).sum() / w.sum())
        apart = np.abs(res['unit'][:4, 0][k] / one - 1).max()
        print('  one number for the arm            %.3f (the joints are within %.0f %% of it)' % (one, 100 * apart))
        print('  the wrist gave up to %.2f rad under the mass (taken into account)' % res['sag'])
        if 'sensor' in res:
            b, l = res['sensor']
            print('  force sensor: weighs the tool as %s kg per axis, with the mass %s; the mass as %.3f kg (true %.3f)'
                  % (b.round(3), l.round(3), l.mean() - b.mean(), a.mass))
        if a.write:
            save(Arm(a.arm), dict(torque_unit=round(one, 3)), 'analyse_tour.py', [a.payload])
            print('The links are solved anew for it: python -m wam_sim.complete %s' % a.arm)


if __name__ == '__main__':
    main()
