"""The identification experiments against a simulated arm whose values are known: each analysis must
give back what was put in. About 4 min."""
import os
import re
import sys

import numpy as np
import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'experiments'))

import analyse_link  # noqa: E402
import analyse_small  # noqa: E402
import analyse_tour  # noqa: E402
import analyse_wrist  # noqa: E402
import common  # noqa: E402
import make_slow_tests  # noqa: E402
import make_tour  # noqa: E402
from simulate import Player, simulate  # noqa: E402

from wam_sim import mjcf  # noqa: E402
from wam_sim.arm import Arm  # noqa: E402


def test_builtin_path_is_the_programs():
    """experiments/common.py carries the same Fourier table as robot/wam_excitation.cpp."""
    src = open(os.path.join(ROOT, 'robot', 'wam_excitation.cpp')).read()
    v = np.array([float(x) for x in re.search(r'a_b_q0_full\[77\] = \{(.*?)\};', src, re.S).group(1).split(',')])
    assert np.array_equal(common.EXC_A, v[:20].reshape(4, 5))
    assert np.array_equal(common.EXC_B, v[35:55].reshape(4, 5))
    assert np.array_equal(common.EXC_Q0, v[70:74])
    q, dq = common.builtin_excitation(np.linspace(0, common.EXC_PERIOD, 2001))
    assert (q > common.LOWER[:4] + 0.05).all() and (q < common.UPPER[:4] - 0.05).all()
    assert np.allclose(np.gradient(q, common.EXC_PERIOD / 2000, axis=0)[1:-1], dq[1:-1], atol=2e-3)


@pytest.fixture(scope='module')
def tour(tmp_path_factory):
    d = tmp_path_factory.mktemp('tour')
    t, s, wins = make_tour.schedule(6.0)                       # twice the usual speed, to keep the test short
    q = make_tour.path(s)
    path = str(d / 'tour.txt')
    common.write(path, t, q, np.gradient(q, t, axis=0), 'tour', dict(kind='tour', slow=6.0, wrist=False, period=common.EXC_PERIOD,
                                                                   passes=wins, centre=[float(x) for x in q[0]] + [0.0] * 3))
    return path, common.read(path)[2]


def test_tour_recovers_tilt_gains_and_payload(tour):
    path, meta = tour
    gain, tilt, mass, com = [1.0, 0.9, 1.1, 1.05, 1.0, 1.0, 1.0], (0.10, -0.15), 0.5, (0.0, 0.0, 0.15)
    cut = lambda L: dict(L, q=L['q'][:, :4], tau=L['tau'][:, :4], q_all=L['q'])
    nominal = analyse_tour.split(cut(simulate('slax', path)), meta)
    bare = analyse_tour.split(cut(simulate('slax', path, ft=True, tilt=tilt, gain=gain)), meta)
    loaded = analyse_tour.split(cut(simulate('slax', path, ft=True, tilt=tilt, gain=gain, payload=(mass,) + com)), meta)
    st = analyse_tour.standing('slax', bare, nominal)
    assert np.allclose(st['tilt'], tilt, atol=0.02)
    assert np.allclose(st['scale'][1:4], 1 / np.array(gain[1:4]), atol=0.02)
    assert (st['after'] < 0.15).all() and st['before'][1] > 1.0
    res = analyse_tour.payload_units('slax', bare, loaded, mass, com)
    unit = Arm('slax').unit
    assert np.allclose(res['unit'][1:4, 0], unit / np.array(gain[1:4]), rtol=0.04)
    tool, with_mass = res['sensor']
    assert abs(with_mass.mean() - tool.mean() - mass) < 0.02 and abs(tool.mean() - Arm('slax').tool['m']) < 0.02


def test_wrist_friction_recovered(tmp_path):
    """Motor-side and joint-side friction of the J5/J6 differential, from the joint and one-motor sweeps."""
    true = dict(coulomb=[0.012, 0.008, 0.004], viscous=[2e-4, 1e-4, 5e-5], joint=[0.03, 0.02])
    arm = Arm('slax')
    pl = Player('slax', wrist_friction=true)
    logs = []
    for axis in ('j5', 'j6', 'm5', 'm6', 'j7'):
        centre, u, F = make_slow_tests.EVERY[axis]
        ratio = np.abs(arm.j2mp @ np.array(u, float)).max()
        kp = min(arm.kp[4:6]) if axis[0] == 'm' else arm.kp[int(axis[1]) - 1]
        path = str(tmp_path / ('slow_%s_A.txt' % axis))
        make_slow_tests.make(path, axis, make_slow_tests.ladder(ratio, 0.52 / ratio + 2 * F / kp), axis, arm.j2mp, float(kp))
        logs.append((axis, pl.play(path), common.read(path)[2]))
    c, v, cj, _ = analyse_wrist.fit('slax', logs)
    assert np.allclose(c, true['coulomb'], rtol=0.05)
    assert np.allclose(cj, true['joint'], rtol=0.15)
    assert np.allclose(v[2], true['viscous'][2], rtol=0.1)
    c2, _, cj2, _ = analyse_wrist.fit('slax', [x for x in logs if x[0] in ('j5', 'j6', 'j7')])
    assert np.isnan(cj2).all()                                 # without a one-motor sweep the two sides cannot be told apart


def test_small_loops_show_the_friction_before_it_slides(tmp_path):
    """The small loops on J1: a spring with little loss while the motor moves a few counts, the
    friction's own level once it slides; and the live configuration changes the controller only."""
    arm = Arm('slax')
    centre, u, F = make_slow_tests.EVERY['j1']
    path = str(tmp_path / 'slow_j1_C.txt')
    make_slow_tests.make(path, 'j1', make_slow_tests.small(42.0, float(arm.kp[0]), F), 'j1', arm.TM, float(arm.kp[0]))
    log = Player('slax').play(path)
    rows = analyse_small.loops(log['t'], log['q'], log['tau'], common.read(path)[2])
    level = 42.0 * arm.motor_w[0].sum()                         # J1's sliding friction in the model, N m
    small, large = rows[1], rows[0]
    assert small[2] < 5 and small[4] < 0.05 * small[1]         # a few counts, a spring with no loss
    assert large[2] > 100 and 0.7 * level < large[4] < 1.05 * level
    assert small[3] > 5 * large[3]                              # stiffer the smaller the motion
    assert np.allclose(rows[11][1:4], rows[4][1:4], rtol=0.1)   # the repeated size gives the same loop

    now = Arm('slax', now=True)
    assert arm.kd[3] == 0.8 and now.kd[3] == 2.0 and list(now.kp[4:6]) == [30.0, 25.0]
    assert np.array_equal(arm.delta, now.delta) and arm.tool['m'] == now.tool['m']
    assert not np.allclose(arm.gravity.mu, now.gravity.mu)


def test_link_side_ratio_finds_the_drive_spring():
    """The force sensor's ratio is 1 on a rigid arm and peaks at the drive's resonance on an elastic one."""
    import jax.numpy as jnp
    path = os.path.join(common.out_dir('slax'), 'chirp_j1_lo.txt')
    if not os.path.exists(path):
        pytest.skip('run experiments/make_chirps.py first')
    _, ref, meta = common.read(path)
    tab = lambda L: analyse_link.table(*analyse_link.ratio('slax', L, ref[:, 0], meta['t0'], meta['t1']))
    rigid = tab(Player('slax', ft=True).play(path))
    assert np.all(np.abs(rigid[rigid[:, 0] < 15, 1] - 1) < 0.1)
    pl = Player('slax', elastic=True, ft=True)
    p0 = pl.sim.params()

    def with_spring(K):
        Ks = np.asarray(p0.stiffness).copy()
        Ks[0] = K
        C = mjcf.drive_damping(Ks, np.asarray(p0.armature[:4]), 0.15, np.asarray(pl.sim.arm.TM))
        return tab(pl.play(path, p0._replace(stiffness=jnp.asarray(Ks), damping=jnp.asarray(C))))
    soft, stiff = with_spring(4000.0), with_spring(16000.0)
    assert soft[:, 1].max() > 1.5 and stiff[:, 1].max() > 1.5
    assert soft[np.argmax(soft[:, 1]), 0] < stiff[np.argmax(stiff[:, 1]), 0]      # a stiffer spring peaks higher up
    assert analyse_link.distance(soft, stiff) > 0.2


def test_battery_keeps_each_file(tmp_path, monkeypatch):
    """A battery of a 4-joint 500 Hz file and a 7-joint 100 Hz file holds both, rows unchanged."""
    import json
    import make_battery
    monkeypatch.setattr(make_battery, 'out_dir', lambda arm: str(tmp_path))
    t5, t1 = np.arange(0, 4.0001, 0.002), np.arange(0, 6.0001, 0.01)
    a = common.POSE[:4] + 0.1 * np.sin(t5)[:, None] * np.ones(4)
    b = np.concatenate([np.tile(common.POSE_J2[:4], (len(t1), 1)), 0.2 * np.sin(t1)[:, None] * np.ones(3)], 1)
    common.write(str(tmp_path / 'a.txt'), t5, a, np.gradient(a, t5, axis=0), 'a', dict(centre=list(common.POSE[:4])))
    common.write(str(tmp_path / 'b.txt'), t1, b, np.gradient(b, t1, axis=0), 'b', {})
    T, runs, nj = make_battery.join('slax', 'both', ['a', 'b'])
    x = np.loadtxt(str(tmp_path / 'both.txt'))
    assert nj == 7 and x.shape[1] == 15 and abs(x[1, 0] - 0.002) < 1e-9
    ra, rb = runs
    ka = (x[:, 0] >= ra['t0'] - 1e-6) & (x[:, 0] <= ra['t0'] + ra['duration'] + 1e-6)
    assert np.allclose(x[ka, 1:5], a, atol=1e-6) and np.allclose(x[ka, 5:8], 0)
    kb = np.flatnonzero((x[:, 0] >= rb['t0'] - 1e-6) & (x[:, 0] <= rb['t0'] + rb['duration'] + 1e-6))
    assert np.allclose(x[kb[::5], 1:8], b, atol=1e-6)                       # every fifth row is the 100 Hz file's
    assert np.abs(np.diff(x[:, 1:8], axis=0)).max() / 0.002 < 0.9          # the move between them is slow
    assert json.load(open(str(tmp_path / 'both.json')))['joints'] == 7

