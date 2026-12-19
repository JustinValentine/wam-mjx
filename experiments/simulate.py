"""Play a trajectory file in the simulator and write the log the arm program would: a dry run of an
experiment and its analysis, or a test of an analysis against an arm whose values are known.

    python experiments/simulate.py [--arm slax] FILE LOG [--elastic] [--ft] [--payload KG X Y Z]
                                   [--tilt GX GY] [--gain G1 ... G7]

FILE: a trajectory file (a path, or a name in experiments/out/<arm>). LOG: where the log goes
(t q dq tau of every joint at 500 Hz; with --ft the sensor's ten columns too, see wam_sim/logs.py).
--payload: a point mass at X Y Z in the tool frame (DH frame 7). --tilt: gravity's horizontal part
in the base frame, m/s^2 (a base that is not level). --gain: delivered torque per commanded torque,
per joint, relative to the arm's torque unit.
"""
import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np

from common import POSE, out_dir, read

jax.config.update('jax_enable_x64', True)


def references(path):
    """(t, refs (n, 7), meta) at 500 Hz, as the program plays the file: it interpolates, and joints
    the file does not give hold where they are (here: the file's "centre", wrist at zero)."""
    t, q, meta = read(path)
    centre = np.zeros(7)
    c = np.asarray(meta.get('centre', POSE), float)
    centre[:len(c)] = c
    refs = np.tile(centre, (len(t), 1))
    refs[:, :q.shape[1]] = q
    if t[1] - t[0] > 0.0021:
        t5 = np.arange(0.0, t[-1] + 1e-9, 0.002)
        refs = np.stack([np.interp(t5, t, refs[:, j]) for j in range(7)], 1)
        t = t5
    return t, refs, meta


class Player:
    """The simulated arm, built and compiled once, for playing several files or several sets of values."""

    def __init__(self, arm, elastic=False, ft=False, payload=None, tilt=None, **build):
        """build: further arguments of wam_sim.mjcf.build (e.g. wrist_friction)."""
        from wam_sim import mjcf
        from wam_sim.sim import Sim
        self.ft = ft
        xml = mjcf.build(arm, elastic=elastic, meshes=False, payload=payload, tilt=tilt, ft=ft, **build)
        self.sim = Sim(arm, xml=xml, elastic=elastic)
        sim = self.sim

        def step(carry, r):
            p, st = carry
            st, lg = sim.cycle(p, st, r)
            if ft:
                lg['ft'] = st.data.sensordata
            return (p, st), lg
        self._roll = jax.jit(lambda p, st, rr: jax.lax.scan(step, (p, st), rr))

    def play(self, path, p=None, chunk=25000):
        """The log of the file (dict: t, q, dq, tau, q_true, and with ft: ft_f, ft_t, ft_a, ft_new).
        p: the arm's values (Sim.params()), default the nominal arm."""
        p = self.sim.params() if p is None else p
        t, refs, _ = references(path)
        st = self.sim.init(p, jnp.asarray(refs[0]))
        parts = []
        for i in range(0, len(refs), chunk):                   # in chunks: a shorter last one compiles again
            (_, st), lg = self._roll(p, st, jnp.asarray(refs[i:i + chunk]))
            parts.append({k: np.asarray(v) for k, v in lg.items()})
        out = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
        log = dict(t=t, q=out['q'], dq=out['dq'], tau=out['tau'], q_true=out['q_true'])
        if self.ft:
            log.update(ft_f=out['ft'][:, :3], ft_t=out['ft'][:, 3:6], ft_a=out['ft'][:, 6:9], ft_new=np.ones(len(t)))
        return log


def simulate(arm, path, elastic=False, ft=False, payload=None, tilt=None, gain=None, offset=None):
    """The log of the file played on the simulated arm. gain (7,): the joints' torque gain in place of
    the arm's; offset (4,): N m added to the J1-J4 offsets."""
    pl = Player(arm, elastic, ft, payload, tilt)
    p = pl.sim.params(fric_scale=None if offset is None else dict(offset_add=pl.sim.arm.offset_add + np.asarray(offset)))
    if gain is not None:
        p = p._replace(gain=jnp.asarray(gain, float))
    return pl.play(path, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('file')
    ap.add_argument('log')
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--elastic', action='store_true')
    ap.add_argument('--ft', action='store_true')
    ap.add_argument('--payload', type=float, nargs=4, metavar=('KG', 'X', 'Y', 'Z'))
    ap.add_argument('--tilt', type=float, nargs=2, metavar=('GX', 'GY'))
    ap.add_argument('--gain', type=float, nargs=7)
    a = ap.parse_args()
    from wam_sim.logs import write_log
    f = a.file if os.path.exists(a.file) else os.path.join(out_dir(a.arm), a.file if a.file.endswith('.txt') else a.file + '.txt')
    log = simulate(a.arm, f, a.elastic, a.ft, a.payload, a.tilt, a.gain)
    write_log(a.log, log)
    print('%s: %.0f s, %d joints%s' % (a.log, log['t'][-1], log['q'].shape[1], ', with the force sensor' if a.ft else ''))


if __name__ == '__main__':
    main()
