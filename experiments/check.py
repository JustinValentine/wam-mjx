"""Play trajectory files through the simulator before they go to the arm: peak commanded torque
against libbarrett's limit, the torque at the motors, the largest lag against the program's 0.1 rad
stop, and a simulated log of each run (out/<arm>/sim/<file>_<rigid|elastic>.npz, for analyse_chirp.py).

    python experiments/check.py [--arm slax] FILE ...       FILE: a path, or a name in experiments/out/<arm>; default all
    python experiments/check.py tour --payload 1.0 0 0 0.15     the same with a mass on the tool

A file is fit to run if every line says ok. The controller is the arm's of today (arm.json
"config_now", where the arm has one), since that is what will play the file. Unless the arm's arm.json has "wrist_friction", the
wrist has no friction in the model, and its rows only check the references.

--payload KG X Y Z: a point mass at X Y Z (m) from the middle of the flange, z out of it, which the arm's
gravity compensation does not know about, as on the arm. The wrist's position loop is soft and holds about
5 N m: a mass that is too heavy or too far out shows here as lag or as torque at the limit.
"""
import argparse
import glob
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

from common import MAX_LAG, out_dir, references

jax.config.update('jax_enable_x64', True)

# On slax motor 3 (of the J2/J3 differential) gave no more than 1.39 N m; past that the controller
# winds up and the safety board cuts the motors at about 2.2. The simulator has no such limit, so it
# is checked here, with a margin.
MOTOR_OK = 1.05


def motor_peak(tau, TM):
    """Largest commanded torque on motors 1-4 (N m at the motor) for joint torques J1-J4: tau_m = TM^-T tau."""
    return float(np.abs(tau[:, :4] @ np.linalg.inv(TM)).max())


def play(sim, roll, p, path):
    t, refs, meta = references(path, sim.arm.dof)
    s = sim.init(p, jnp.asarray(refs[0]))
    _, out = roll(p, s, jnp.asarray(refs))
    return t, refs, meta, {k: np.asarray(out[k]) for k in ('q', 'dq', 'tau')}


def check(arm, files, payload=None):
    """Play the files (paths) on the rigid and the elastic arm, print a line for each, and keep the runs in
    out/<arm>/sim/ and the verdicts in out/<arm>/check.json. Returns the names of the files not fit to run."""
    from wam_sim import controller, mjcf
    from wam_sim.sim import Sim
    out = out_dir(arm)
    os.makedirs(os.path.join(out, 'sim'), exist_ok=True)
    bad = []
    for label, el in (('rigid', False), ('elastic', True)):
        xml = mjcf.build(arm, elastic=el, meshes=False, payload=payload) if payload else None
        sim = Sim(arm, elastic=el, xml=xml, now=True)       # the arm's gains and gravity calibration of today
        p = sim.params()
        roll = jax.jit(sim.rollout)
        grav = jax.jit(jax.vmap(lambda q: controller.gravity(p.ctrl, q)))
        for path in files:
            t, refs, meta, res = play(sim, roll, p, path)
            u = res['tau'] - np.asarray(grav(jnp.asarray(res['q'])))          # the controller's part
            lag = np.abs(refs - res['q']).max(0)
            mot = motor_peak(res['tau'], sim.arm.TM)
            lim = np.asarray(p.ctrl.u_limit)
            ok = lag.max() < MAX_LAG and np.all(np.abs(u).max(0) < 0.9 * lim) and mot < MOTOR_OK
            j = int(np.argmax(np.abs(u).max(0) / lim))
            print('%-8s %-22s torque peak %.2f N m on J%d (limit %.0f), largest lag %.4f rad (stop at %.1f), '
                  'motor torque %.2f N m (keep under %.2f)  %s' % (
                      label, os.path.basename(path), np.abs(u[:, j]).max(), j + 1, lim[j], lag.max(), MAX_LAG,
                      mot, MOTOR_OK, 'ok' if ok else 'NOT OK'), flush=True)
            if not ok:
                bad.append(os.path.basename(path))
            name = os.path.basename(path)[:-4]
            if payload:
                continue                                    # the saved runs are of the arm alone
            np.savez_compressed(os.path.join(out, 'sim', '%s_%s.npz' % (name, label)), t=t, ref=refs, **res)
    if not payload:
        note(out, files, bad)
    return sorted(set(bad))


def note(out, files, bad):
    """out/<arm>/check.json: per file the verdict and what was checked (wam status and the next person read it)."""
    path = os.path.join(out, 'check.json')
    seen = json.load(open(path)) if os.path.exists(path) else {}
    for f in files:
        if os.path.dirname(os.path.abspath(f)) == os.path.abspath(out):
            seen[os.path.basename(f)] = dict(ok=os.path.basename(f) not in bad, size=os.path.getsize(f), mtime=os.path.getmtime(f))
    json.dump(seen, open(path, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='*')
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--payload', type=float, nargs=4, metavar=('KG', 'X', 'Y', 'Z'))
    a = ap.parse_args()
    out = out_dir(a.arm)
    # a bare name (chirp_j1_lo or chirp_j1_lo.txt) is looked up in the arm's output folder
    files = [f if os.path.exists(f) else os.path.join(out, f if f.endswith('.txt') else f + '.txt') for f in a.files]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        sys.exit('not found: %s. The make_*.py scripts here write the files.' % ' '.join(missing))
    files = files or sorted(glob.glob(os.path.join(out, '*.txt')))
    if not files:
        sys.exit('no trajectory files in %s. The make_*.py scripts here write them.' % out)
    bad = check(a.arm, files, a.payload)
    if bad:
        print('do not run: %s' % ' '.join(bad))
        if any('chirp' in b for b in bad):
            print('Weaker chirps: python experiments/make_session.py --arm %s --level 0.8, then check again.' % a.arm)
        sys.exit(1)


if __name__ == '__main__':
    main()
