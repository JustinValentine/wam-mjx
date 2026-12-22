"""wam new, status, set and config, and the session each kind of arm gets. Nothing here needs an arm. About 1 min."""
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'experiments'))

from wam_sim import cli  # noqa: E402


@pytest.fixture
def lab(tmp_path):
    """run(command ...) with the arms' folders and the experiments' files in a folder of their own."""
    env = dict(os.environ, WAM_SIM_ARMS=str(tmp_path / 'arms'), WAM_SIM_OUT=str(tmp_path / 'out'), PYTHONPATH=ROOT)

    def run(*args, ok=True):
        first = ['-m', 'wam_sim.cli'] if args[0] != 'python' else []
        r = subprocess.run([sys.executable] + first + list(args[0 if first else 1:]), cwd=ROOT, env=env, capture_output=True, text=True)
        assert (r.returncode == 0) == ok, r.stdout + r.stderr
        assert 'Traceback' not in r.stderr, r.stderr
        return r.stdout + r.stderr
    run.arms, run.out = tmp_path / 'arms', tmp_path / 'out'
    run.spec = lambda name: json.load(open(run.arms / name / 'arm.json'))
    return run


def barrett(dof):
    return os.path.join(ROOT, 'arms', 'wam%d' % dof, 'config')


def test_readme_table_is_the_tools():
    """arms/README.md explains every value arm.json may hold, no more and no less, and the simulator reads no other."""
    text = open(os.path.join(ROOT, 'arms', 'README.md')).read()
    table = text[text.index('## Every value in arm.json'):]
    in_table = {k for row in re.findall(r'^\| (`.*?) \|', table, re.M) for k in re.findall(r'`(\w+)`', row)}
    assert in_table == set(cli.SIZES)
    src = ''.join(open(os.path.join(ROOT, 'wam_sim', f)).read() for f in ('arm.py', 'sim.py', 'mjcf.py', 'complete.py'))
    read = set(re.findall(r"spec(?:\.get\(|\[)'(\w+)'", src))
    assert read and read <= set(cli.SIZES)


@pytest.mark.parametrize('dof, sensor', [(4, False), (7, False), (7, True)])
def test_new_arm(lab, dof, sensor):
    text = lab('new', 'mine', '--config', barrett(dof), '--tool', '0.9', '0', '0', '0.05', *(['--sensor'] if sensor else []))
    assert '%d-DOF WAM' % dof in text and "Barrett's catalogue" in text
    spec = lab.spec('mine')
    assert spec['sensor'] is sensor and spec['borrow'] == 'slax' and (lab.arms / 'mine' / 'ft.json').exists() is sensor
    text = lab('status', 'mine')
    assert '%d joints, %s force/torque sensor' % (dof, 'with a' if sensor else 'no') in text
    assert "Barrett's catalogue" in text and 'borrowed from slax' in text and 'robot/build/wam_excitation' in text
    before = open(lab.arms / 'mine' / 'arm.json').read()
    assert 'exists' in lab('new', 'mine', '--config', barrett(dof), ok=False)       # never written over
    assert open(lab.arms / 'mine' / 'arm.json').read() == before
    out = lab('python', '-c', "from wam_sim.arm import Arm; a = Arm('mine'); print(a.dof, a.tool['m'], a.fit)")
    assert out.split() == [str(dof), '0.9', 'None']


def test_new_refuses_what_it_cannot_do(lab, tmp_path):
    assert 'letters' in lab('new', '../x', '--config', barrett(4), ok=False)
    lab('new', 'x', '--config', str(tmp_path / 'nowhere'), ok=False)
    d = tmp_path / 'gimbals'
    shutil.copytree(barrett(7), d)
    conf = next(f for f in os.listdir(d) if f.startswith('wam7') and f.endswith('.conf'))
    s = open(d / conf).read()
    open(d / conf, 'w').write(re.sub(r'\bwam7w\b', 'wam7g', s))
    text = lab('new', 'x', '--config', str(d / conf), ok=False)
    assert 'wam7g' in text or 'imbal' in text
    assert not (lab.arms / 'x').exists()


def test_set_keeps_the_old_file(lab):
    lab('new', 'mine', '--config', barrett(4))
    text = lab('set', 'mine', 'offset_add', '0.1', '-0.2', '0', '-0.05')            # minus signs are values
    assert '0.1 -0.2 0 -0.05' in text and lab.spec('mine')['offset_add'] == [0.1, -0.2, 0.0, -0.05]
    assert len(os.listdir(lab.arms / 'mine' / 'old')) == 1
    assert 'offset_add' not in json.load(open(next((lab.arms / 'mine' / 'old').iterdir())))
    lab('set', 'mine', 'damping_ratio', '0.3')
    lab('set', 'mine', 'damping_ratio', '0.3', '0.2', '0.3', '0.4')
    lab('set', 'mine', 'tool', '0.5', '0', '0', '-0.02')
    assert lab.spec('mine')['tool'] == 'tool.conf'
    before = open(lab.arms / 'mine' / 'arm.json').read()
    for bad in (['offset_add', '1', '2'], ['torque_unit', '-1'], ['stiffness', 'a', 'b', 'c', 'd'], ['no_such', '1'],
                ['fit', 'nothing.json'], ['tool', '-1', '0', '0', '0'], ['joint_gain'] + ['1'] * 7):
        lab('set', 'mine', *bad, ok=False)
    assert open(lab.arms / 'mine' / 'arm.json').read() == before
    lab('set', 'mine', 'offset_add', '--default')
    assert 'offset_add' not in lab.spec('mine')
    assert 'torque_unit' in lab('set', 'mine')                                      # the list of values


def test_config_of_today(lab, tmp_path):
    lab('new', 'mine', '--config', barrett(4))
    d = tmp_path / 'today'
    shutil.copytree(barrett(4), d)
    s = open(d / 'wam4.conf').read()
    kp = re.search(r'joint_position_control:.*?kp\s*=\s*\(\s*([\d.]+)', s, re.S)
    open(d / 'wam4.conf', 'w').write(s[:kp.start(1)] + '777' + s[kp.end(1):])
    assert '777' in lab('config', 'mine', '--config', str(d))
    out = lab('python', '-c', "from wam_sim.arm import Arm; print(Arm('mine').kp[0], Arm('mine', now=True).kp[0])")
    assert out.split()[1] == '777.0' and out.split()[0] != '777.0'
    assert re.search(r'gains kp +777 .*config_now', lab('status', 'mine'))


def test_picture_has_its_own_options(lab):
    assert '--palette' in lab('picture', '--help')
    assert 'nothing.dat' in lab('picture', 'nothing.dat', 'x.png', ok=False)


def test_session_follows_the_arm(lab):
    """4 joints: no wrist file and nothing that asks for the sensor. 7 joints with it: the wrist and --ft."""
    for name, dof, sensor in (('four', 4, False), ('seven', 7, True)):
        lab('new', name, '--config', barrett(dof), *(['--sensor'] if sensor else []))
        text = lab('python', 'experiments/make_session.py', '--arm', name)
        lines = open(lab.out / name / 'session.list').read().split()
        assert ('--no-ft' in lines) is (not sensor) and '--ft' not in text
        files = [r['name'] for b in lines if not b.startswith('--') for r in json.load(open(lab.out / name / (b + '.json')))['runs']]
        assert any(re.search('wrist|_[jm][567]_', f) for f in files) is (dof == 7)
        assert {'slow_j1_A', 'slow_m2_A', 'chirp_up_j2_hi', 'tour'} <= set(files)
        with open(lab.out / name / (lines[-1] + '.txt')) as f:
            f.readline()
            assert len(f.readline().split()) in ((9,) if dof == 4 else (9, 15))
        assert 'experiments/check.py --arm %s' % name in lab('python', 'experiments/make_session.py', '--arm', name)
    if not shutil.which('sh'):
        return
    script = open(os.path.join(ROOT, 'robot', 'run_session.sh')).read()             # the list plays with a stand-in program
    top = lab.arms.parent / 'top'
    (top / 'robot' / 'build').mkdir(parents=True)
    open(top / 'robot' / 'run_session.sh', 'w').write(script)
    prog = top / 'robot' / 'build' / 'wam_excitation'
    open(prog, 'w').write('#!/bin/sh\necho "$@"\n')
    os.chmod(prog, 0o755)
    env = dict(os.environ, WAM_SIM_ARMS=str(lab.arms), WAM_SIM_OUT=str(lab.out))
    play = lambda name: subprocess.run(['sh', 'robot/run_session.sh', name], cwd=top, env=env, capture_output=True, text=True).stdout
    for name, ft in (('four', False), ('seven', True)):
        blocks = [b + '.txt' for b in open(lab.out / name / 'session.list').read().split() if not b.startswith('--')]
        seen = {b: dict(ok=True, size=os.path.getsize(lab.out / name / b), mtime=0.0) for b in blocks}
        verdicts = lambda v: json.dump(v, open(lab.out / name / 'check.json', 'w'), indent=1)      # as check.py's note() writes them
        assert play(name).startswith('Not played') and all(b[:-4] in play(name) for b in blocks)   # never checked
        for change in (dict(ok=False), dict(size=5)):                                              # failed, or changed since
            verdicts(dict(seen, **{blocks[1]: dict(seen[blocks[1]], **change)}))
            assert play(name).startswith('Not played') and blocks[1][:-4] in play(name) and blocks[0][:-4] not in play(name)
        verdicts(seen)
        out = play(name)
        assert out.startswith('--trajectory ') and ('--ft' in out.split()) is ft and '--no-ft' not in out
        assert out.count('%s_session_' % name) == len([b for b in open(lab.out / name / 'session.list') if 'session' in b])


def test_wrist_files_say_so_on_four_joints(lab):
    lab('new', 'four', '--config', barrett(4))
    assert 'wrist' in lab('python', 'experiments/make_tour.py', '--arm', 'four', '--wrist', ok=False)
    assert 'wrist' in lab('python', 'experiments/make_slow_tests.py', '--arm', 'four', 'j5', ok=False)


def test_fit_refuses_bad_logs(lab):
    pytest.importorskip('cvxpy')
    lab('new', 'four', '--config', barrett(4))
    assert 'four_excite_1.dat' in lab('fit', 'four', ok=False)
    logs = lab.arms / 'four' / 'logs'
    t = np.arange(0, 20.0, 0.004)
    np.savetxt(logs / 'four_excite_1.dat', np.c_[t, np.zeros((len(t), 8))], fmt='%.4f')
    assert 'stopped early' in lab('fit', 'four', ok=False)
    np.savetxt(logs / 'four_excite_1.dat', np.c_[t, np.zeros((len(t), 5))], fmt='%.4f')
    assert 'columns' in lab('fit', 'four', ok=False)
    assert 'fit' not in lab.spec('four')


def seen_by_joints(name, q):
    """(gravity torque, inertia at each joint with the motors' rotors) of the simulator's J1-J4, real units."""
    import mujoco
    from wam_sim.sim import Sim
    s = Sim(name)
    m, d, ix = s.model, mujoco.MjData(s.model), np.asarray(s.dadr)[:4]
    TM = np.asarray(s.arm.TM)
    m.tendon_armature[:] = 0.0                                                      # the rotors are added by hand below
    rotors = np.diag(TM.T @ np.diag(np.asarray(s.params().armature)[:4]) @ TM)

    def torque(x, a):
        d.qpos[np.asarray(s.qadr)[:4]], d.qvel[:], d.qacc[:] = x, 0.0, 0.0
        d.qacc[ix] = a
        mujoco.mj_inverse(m, d)
        return d.qfrc_inverse[ix].copy()
    g = np.array([torque(x, np.zeros(4)) for x in q])
    return g, np.array([[torque(x, np.eye(4)[j])[j] - gx[j] for j in range(4)] for x, gx in zip(q, g)]) + rotors


def test_fit_gives_back_a_known_4_dof_arm(lab, monkeypatch):
    """The minimum path, wam new, an excitation run and wam fit, on a simulated 4-DOF arm of known values."""
    pytest.importorskip('cvxpy')
    for name in ('true', 'mine'):
        lab('new', name, '--config', barrett(4), '--tool', '0.8', '0.01', '0', '0.06')
    lab('set', 'true', 'torque_unit', '0.85')
    lab('set', 'true', 'offset_add', '0.4', '-0.5', '0.2', '-0.1')
    lab('python', 'experiments/simulate.py', '--arm', 'true', 'excite', str(lab.arms / 'mine' / 'logs' / 'mine_excite_1.dat'))
    lab('fit', 'mine')
    spec = lab.spec('mine')
    assert abs(spec['torque_unit'] - 0.85) < 0.03 and (lab.arms / 'mine' / 'links.json').exists()
    import wam_sim.arm
    monkeypatch.setattr(wam_sim.arm, 'ARMS', str(lab.arms))
    true, mine = wam_sim.arm.Arm('true'), wam_sim.arm.Arm('mine')
    q = np.random.default_rng(0).uniform([-2, -1.5, -2, -0.5], [2, 1.5, 2, 2.7], (60, 4))
    (g0, I0), (g, I) = seen_by_joints('true', q), seen_by_joints('mine', q)
    assert np.sqrt(((g - g0) ** 2).mean(0)).max() < 0.3                             # N m, of up to 13 on J2
    assert (np.abs(np.median(I / I0, 0) - 1) < 0.15).all()                          # 0.7 on J4 with the controller's own filters
    level = lambda a: np.abs(a.TM.T) @ a.motor_w.sum(1) + np.r_[0.0, a.joint_w.sum(1), 0.0]
    assert np.allclose(level(mine), level(true), rtol=0.1)
    assert abs(mine.offset[0] - 0.4) < 0.05


def test_springs_are_written_joint_by_joint(lab):
    """A clear spring is written for its joint alone; no gain over a rigid drive, or the end of the grid, is not."""
    lab('new', 'mine', '--config', barrett(4))
    put = "import sys; sys.path.insert(0, 'experiments'); import common; from wam_sim.arm import Arm; " \
          "common.save_drive(Arm('mine'), %d, (%g, %g, 0.4), 0.2, 'analyse_chirp.py')"
    lab('python', '-c', put % (0, 0.05, 8000))
    first = lab.spec('mine')
    assert first['stiffness'][0] == 8000 and 'J1; not measured: J2 J3 J4' in first['sources']['stiffness']
    assert first['ranges']['stiffness'][0][0] < 8000 < first['ranges']['stiffness'][1][0]
    assert 'nothing written' in lab('python', '-c', put % (1, 0.19, 8000))
    assert 'nothing written' in lab('python', '-c', put % (1, 0.05, 64000))
    assert lab.spec('mine') == first
    lab('python', '-c', put % (2, 0.05, 2000))
    spec = lab.spec('mine')
    assert spec['stiffness'] == [8000] + first['stiffness'][1:2] + [2000] + first['stiffness'][3:]
    assert 'J1 J3; not measured: J2 J4' in spec['sources']['stiffness']


def test_analyses_follow_the_arm():
    """Springs by the sensor only if there is one, the coupled joints first, --write only where a value is written."""
    import analyse_session
    from wam_sim.arm import Arm
    made = {'session_1_tour': ['tour', 'tour_wrist'], 'session_3_chirps_up': ['chirp_up_j%d_hi' % j for j in (1, 2, 3, 4)]}
    for sensor, script in ((True, 'analyse_link.py'), (False, 'analyse_chirp.py')):
        todo = analyse_session.commands(Arm('wam7'), made, sensor, True, False)
        springs = [args[1][9:11] for _, s, args in todo if '--fit' in args and s.endswith(script)]
        assert springs == ['j3', 'j4', 'j1', 'j2'] and all('--write' in args for _, _, args in todo if '--fit' in args)
        assert not any('--write' in args for _, s, args in analyse_session.commands(Arm('wam7'), made, sensor, False, True))
