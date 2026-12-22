"""Play a trajectory file in the simulator and write the log the arm program would: a dry run of an
experiment and its analysis, or a test of an analysis against an arm whose values are known.

    python experiments/simulate.py [--arm slax] FILE LOG [--elastic] [--ft] [--payload KG X Y Z]
                                   [--tilt GX GY] [--gain G1 ... GN]
    python experiments/simulate.py [--arm slax] excite LOG      the built-in 60 s excitation, in its own
                                                                log format (t q1-q4 tau1-tau4, 250 Hz)

FILE: a trajectory file (a path, or a name in experiments/out/<arm>). LOG: where the log goes
(t q dq tau of every joint at 500 Hz; with --ft the sensor's ten columns too, see wam_sim/logs.py).
--payload: a point mass at X Y Z (m) from the middle of the flange, z out of it. --tilt: gravity's horizontal part
in the base frame, m/s^2 (a base that is not level). --gain: delivered torque per commanded torque,
per joint, relative to the arm's torque unit.
"""
import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np

from common import builtin_excitation, full, out_dir, references

jax.config.update('jax_enable_x64', True)


def excitation(dof, seconds=60.0):
    """(t, refs (n, dof)) of the program's built-in excitation: J1-J4 on its path, the wrist at zero. The
    program follows it by velocity control and slows down over the last second; here the position loop does."""
    t = np.arange(0.0, seconds, 0.002)
    left = np.clip(seconds - t, 0.0, 1.0)                                # the last second at a falling rate
    s = np.concatenate([[0.0], np.cumsum(0.5 * (1 - np.cos(np.pi * left[:-1])) * 0.002)])
    return t, np.array([full(q, dof) for q in builtin_excitation(s)[0]])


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
        path: a trajectory file, or 'excite' for the built-in excitation's path.
        p: the arm's values (Sim.params()), default the nominal arm."""
        p = self.sim.params() if p is None else p
        t, refs = excitation(self.sim.arm.dof) if path == 'excite' else references(path, self.sim.arm.dof)[:2]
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
    """The log of the file played on the simulated arm. gain (dof,): the joints' torque gain in place of
    the arm's; offset (4,): N m added to the J1-J4 offsets."""
    pl = Player(arm, elastic, ft, payload, tilt)
    p = pl.sim.params(fric_scale=None if offset is None else dict(offset_add=pl.sim.arm.offset_add + np.asarray(offset)))
    if gain is not None:
        if len(gain) != pl.sim.arm.dof:
            raise SystemExit('--gain needs %d values, one per joint' % pl.sim.arm.dof)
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
    ap.add_argument('--gain', type=float, nargs='+')
    a = ap.parse_args()
    from wam_sim.logs import write_log
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    if a.file == 'excite':
        log = simulate(a.arm, 'excite', a.elastic, False, a.payload, a.tilt, a.gain)
        np.savetxt(a.log, np.column_stack([log['t'], log['q'][:, :4], log['tau'][:, :4]])[::2], fmt='%.9g')
        print('%s: the built-in excitation, %.0f s' % (a.log, log['t'][-1]))
        return
    f = a.file if os.path.exists(a.file) else os.path.join(out_dir(a.arm), a.file if a.file.endswith('.txt') else a.file + '.txt')
    log = simulate(a.arm, f, a.elastic, a.ft, a.payload, a.tilt, a.gain)
    write_log(a.log, log)
    print('%s: %.0f s, %d joints%s' % (a.log, log['t'][-1], log['q'].shape[1], ', with the force sensor' if a.ft else ''))


if __name__ == '__main__':
    main()
