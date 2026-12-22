"""wam: set up your own arm, see what is known about it, and what to do next.

    wam new NAME --config DIR           make the arm's folder from its own libbarrett configuration
    wam status NAME                     every value and where it comes from, and the next command to run
    wam fit NAME                        fit the links, rotors and friction to the excitation runs
    wam set NAME KEY VALUE ...          change one value (wam set NAME lists them)
    wam config NAME --config DIR        the arm's gains or calibration changed: record today's
    wam picture LOG OUT --arm NAME      a figure or a video of what the arm did in a log

wam COMMAND --help says more. The steps, in order: arms/README.md.
"""
import argparse
import datetime
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from . import libconfig
from .arm import ARMS, ROOT, Arm, arm_dir

# What arm.json may hold: (key, size, unit, what it is, where it comes from). size: numbers, or 'dof', 'file',
# 'text', 'group'. The table in arms/README.md is this one (tests/test_cli.py compares them).
KEYS = (
    ('description', 'text', '', 'one line about the arm', 'you'),
    ('config', 'file', '', "libbarrett's configuration: kinematics, gains, limits, gravity calibration, motor ratios", 'wam new'),
    ('group', 'text', '', "the arm's group in it: wam4 or wam7w", 'wam new'),
    ('config_now', 'file', '', 'the configuration of today, if it changed after the fit', 'wam config'),
    ('sensor', 'flag', '', "whether the arm has the wrist's force/torque sensor", 'wam new --sensor'),
    ('tool', 'tool', 'kg, m', 'what is on the flange: mass, and its centre from the middle of the flange (z out)', 'wam set NAME tool KG X Y Z'),
    ('borrow', 'text', '', "another arm whose friction and drive stand in for what is not measured yet", 'wam new'),
    ('fit', 'file', '', 'links 1-4, rotors, friction, offsets', 'wam fit'),
    ('excitation', 'files', '', 'the logs the fit reads', 'wam fit'),
    ('torque_unit', 1, '', 'commanded torque over real torque, one number for the arm', 'analyse_tour.py --payload; wam fit estimates it'),
    ('joint_gain', 'dof', '', "each joint's delivered torque relative to torque_unit", 'analyse_tour.py --payload (you decide)'),
    ('offset_add', 4, 'N m', "standing torque added to the fit's offsets, J1-J4", 'analyse_tour.py'),
    ('base_tilt', 2, 'm/s^2', "gravity's sideways part, for a base that is not level", 'analyse_tour.py (you decide)'),
    ('cogging', 'file', '', 'the torque that repeats with motor angle, J1-J4', 'fit_cogging.py'),
    ('cogging_scale', 1, '', 'how much of it to use, 0 to 1', 'fit_cogging.py'),
    ('stiffness', 4, 'N m/rad', "the cable drive's springs, J1-J4 (elastic model)", 'analyse_chirp.py or analyse_link.py'),
    ('damping_ratio', (1, 4), '', 'their damping, 1 = critical', 'analyse_chirp.py or analyse_link.py'),
    ('wrist_friction', 'group', 'N m', 'friction of motors 5-7 and of J5, J6', 'analyse_wrist.py'),
    ('motor_rotor', 1, 'kg m^2', 'rotor inertia of motors 1-4 (elastic model)', 'the motor data; the default is for 929 g cm^2'),
    ('wrist_rotor', 3, 'kg m^2', 'rotor inertia of motors 5-7', 'the motor data; no script measures it'),
    ('drive', 'file', '', "a complete drive of the arm's own, in place of the borrowed one", 'not made by a script here'),
    ('ranges', 'group', '', 'how far randomize() varies this arm, in place of the usual ranges', 'wam new; the analyses narrow it'),
    ('sources', 'group', '', 'which script, day and log each value came from', 'written with the value'),
)
SIZES = {k[0]: k[1] for k in KEYS}

# The gear ratios (motor turns per joint turn) of motors 1-4 and the kinematics the fit's equations are for.
RATIOS = np.array([[-42.0, 0, 0, 0], [0, 28.25, -16.8155, 0], [0, -28.25, -16.8155, 0], [0, 0, 0, -18.0]])
DH4 = np.array([[-0.5, 0, 0], [0.5, 0, 0], [-0.5, 0.045, 0.55], [0.5, -0.045, 0]])          # alpha/pi, a, d of links 1-4
WRIST = np.array([[-0.5, 0, 0.3], [0.5, 0, 0], [0, 0, 0.06]])                               # and of the wrist's

SLAX_RESIDUAL = np.array([0.52, 0.59, 0.28, 0.20])     # N m rms, what the fit left on slax: a scale to judge by


def stop(text):
    raise SystemExit(text)


def show(path):
    """A path as a person in the repository's top folder would type it."""
    path = os.path.abspath(path)
    return os.path.relpath(path, ROOT) if path.startswith(os.path.abspath(ROOT) + os.sep) else path


def home(path):
    path, h = os.path.abspath(path), os.path.expanduser('~')
    return '~' + path[len(h):] if path.startswith(h + os.sep) else path


def need_clone():
    if not os.path.isdir(os.path.join(ROOT, 'experiments')):
        stop('This needs the experiments and the fit, which are in the repository and not in the installed package.\n'
             'git clone https://github.com/JustinValentine/wam-mjx, then in it: pip install -e ".[fit]"')


def out_dir(name):
    return os.path.join(os.environ.get('WAM_SIM_OUT', os.path.join(ROOT, 'experiments', 'out')), name)


def words(v):
    """A value of arm.json in one short line."""
    if isinstance(v, bool):
        return 'yes' if v else 'no'
    if isinstance(v, (int, float)):
        return '%.6g' % v
    if isinstance(v, (list, tuple, np.ndarray)):
        return ' '.join(words(x) for x in v)
    if isinstance(v, dict):
        return ', '.join('%s %s' % (k, words(x)) for k, x in v.items())
    return str(v)


# --- arm.json ---------------------------------------------------------------

def dumps(spec):
    """arm.json's text: one entry a line, groups one entry a line inside."""
    def one(v, pad):
        if isinstance(v, dict) and v:
            return '{\n' + ',\n'.join('%s  %s: %s' % (pad, json.dumps(k), json.dumps(x)) for k, x in v.items()) + '\n%s}' % pad
        return json.dumps(v)
    return '{\n' + ',\n'.join('  %s: %s' % (json.dumps(k), one(v, '  ')) for k, v in spec.items()) + '\n}\n'


def keep(folder, name):
    """Copy FOLDER/name into FOLDER/old/ under today's date and time. Returns the copy's path (None if there is nothing)."""
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return None
    os.makedirs(os.path.join(folder, 'old'), exist_ok=True)
    stem, ext = os.path.splitext(name)
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    n, to = 1, os.path.join(folder, 'old', '%s_%s%s' % (stem, stamp, ext))
    while os.path.exists(to):
        n, to = n + 1, os.path.join(folder, 'old', '%s_%s-%d%s' % (stem, stamp, n, ext))
    shutil.copy2(path, to)
    return to


def write_arm(folder, changes, source='by hand', backup=True):
    """Change entries of FOLDER/arm.json (None removes one). Prints each before and after, keeps the old file in
    FOLDER/old/, and notes under "sources" where each value came from."""
    path = os.path.join(folder, 'arm.json')
    with open(path) as f:
        spec = json.load(f)
    new, notes = dict(spec), dict(spec.get('sources', {}))
    for k, v in changes.items():
        if v is None:
            new.pop(k, None)
            notes.pop(k, None)
        else:
            new[k] = v
            notes[k] = '%s, %s' % (source, datetime.date.today().isoformat())
    changed = [k for k in changes if new.get(k) != spec.get(k)]
    if not changed:
        print('%s: already so, nothing changed' % show(path))
        return
    notes = {k: v for k, v in notes.items() if k in new or k not in SIZES}
    if notes:
        new.pop('sources', None)
        new['sources'] = notes
    old = keep(folder, 'arm.json') if backup else None
    with open(path + '.new', 'w') as f:
        f.write(dumps(new))
    os.replace(path + '.new', path)
    print(show(path) + (' (the old one is in %s)' % show(old) if old else ''))
    for k in changed:
        print('  %-14s %s  ->  %s' % (k, words(spec[k]) if k in spec else '(not set)', words(new[k]) if k in new else '(not set)'))


# --- the arm's libbarrett configuration ---------------------------------------

def includes(path):
    """The files a libconfig file includes, as written in it."""
    text, pos, out = open(path).read(), 0, []
    while pos < len(text):
        m = libconfig._TOKEN.match(text, pos)
        if not m:
            stop('%s: cannot read it near %r' % (path, text[pos:pos + 40]))
        if m.lastgroup == 'include':
            out.append(re.search(r'"([^"]*)"', m.group()).group(1))
        pos = m.end()
    return out


def collect(main):
    """{name in the new config folder: the file it is copied from} for a configuration and all it includes.
    libbarrett looks for every included file from the main file's folder."""
    base = os.path.dirname(os.path.abspath(main))
    files, todo, missing = {}, [(os.path.basename(main), os.path.abspath(main))], []
    while todo:
        name, path = todo.pop(0)
        if name in files:
            continue
        files[name] = path
        for inc in includes(path):
            p = os.path.normpath(os.path.join(base, inc))
            if not os.path.exists(p) and not os.path.isabs(inc):
                p = os.path.normpath(os.path.join(os.path.dirname(path), inc))
            if not os.path.exists(p):
                missing.append('%s, which %s includes' % (inc, path))
                continue
            inside = os.path.relpath(p, base)
            todo.append((os.path.basename(p) if inside.startswith('..') else inside, p))
    if missing:
        stop('Not found:\n  %s\nCopy the whole folder from the arm\'s computer, with its calibration_data folder.' % '\n  '.join(missing))
    return files


def copy_config(files, to):
    """Write the files into the folder `to`. An include given by its full path becomes a relative one, so the
    copy reads its own files on any computer."""
    names = {p: n for n, p in files.items()}
    for name, path in files.items():
        dst = os.path.join(to, name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        text = open(path).read()

        def local(m):
            inc = m.group(2)
            if not os.path.isabs(inc) or os.path.normpath(inc) not in names:
                return m.group(0)
            return m.group(1) + '"' + os.path.relpath(names[os.path.normpath(inc)], os.path.dirname(name) or '.') + '"'
        with open(dst, 'w') as f:
            f.write(re.sub(r'(@include\s+)"([^"]*)"', local, text))
        shutil.copystat(path, dst)


def find_main(where):
    """The configuration libbarrett would read in a folder: default.conf, or the one file no other includes."""
    where = os.path.expanduser(where)
    if os.path.isfile(where):
        return where
    if not os.path.isdir(where):
        stop('No folder %s. On the arm\'s computer it is ~/.barrett or /etc/barrett (or the folder of the file\n'
             'BARRETT_CONFIG_FILE names). If that is another computer, copy the folder here first.' % where)
    if os.path.exists(os.path.join(where, 'default.conf')):
        return os.path.join(where, 'default.conf')
    confs = sorted(glob.glob(os.path.join(where, '*.conf')))
    used = {os.path.normpath(os.path.join(where, i)) for c in confs for i in includes(c)}
    top = [c for c in confs if os.path.normpath(c) not in used]
    if len(top) != 1:
        stop('%s has no default.conf and %s. Name the file the arm runs with: --config %s' % (
            where, 'no .conf file at all' if not top else 'more than one other: ' + ', '.join(os.path.basename(c) for c in top),
            top[0] if top else os.path.join(where, 'default.conf')))
    return top[0]


def groups(cfg):
    """{name: (joints, why this repository cannot model it or None)} of the arms a configuration defines."""
    out = {}
    for name, g in cfg.items():
        if not (isinstance(g, dict) and isinstance(g.get('kinematics'), dict) and 'low_level' in g):
            continue
        mov = g['kinematics'].get('moving', [])
        dh = np.array([[float(l.get('alpha_pi', 0)), float(l.get('a', 0)), float(l.get('d', 0))] for l in mov])
        why = None
        if len(mov) not in (4, 7):
            why = '%d joints; only 4 and 7 are supported' % len(mov)
        elif not np.allclose(dh[:4], DH4, atol=0.002):
            why = "its first four links are not the standard WAM's"
        elif len(mov) == 7 and not np.allclose(dh[4:], WRIST, atol=0.03):
            why = 'its last three joints are not the WAM wrist (gimbals are not supported)'
        elif not np.allclose(np.array(g['low_level']['j2mp'], float)[:4, :4], RATIOS, rtol=1e-3):
            why = "motor ratios (j2mp) of J1-J4 other than the standard WAM's, which the fit and the one-motor tests assume"
        out[name] = (len(mov), why)
    return out


def read_config(where, group):
    """(main file, files to copy, group, joints, the group's settings) of an arm's configuration, checked."""
    main = find_main(where)
    files = collect(main)
    try:
        cfg = libconfig.read(main)
    except (ValueError, FileNotFoundError) as e:
        stop('%s cannot be read: %s' % (main, e))
    found = groups(cfg)
    good = {n: d for n, (d, why) in found.items() if why is None}
    bad = '\n'.join('  %s: %s' % (n, why) for n, (d, why) in found.items() if why)
    if group is None:
        if not good:
            stop('%s defines no arm this repository can model (4-DOF, or 7-DOF with the wrist).\n%s' % (main, bad))
        if len(good) > 1:
            stop('%s defines %d arms: %s.\nSay which one yours is with --group: wam4 for 4 joints, wam7w for 7 with the wrist.' % (
                main, len(good), ', '.join('%s (%d joints)' % x for x in good.items())))
        group = next(iter(good))
    elif group not in good:
        stop('%s: %s' % (main, 'the group %s cannot be modelled: %s' % (group, found[group][1]) if group in found else
                         'no group %s; it has %s' % (group, ', '.join(found) or 'none')))
    g = cfg[group]
    for need in ('joint_position_control', 'dynamics', 'gravity_compensation'):
        if need not in g:
            stop('%s: %s has no %s%s' % (main, group, need, '. Run bt-wam-gravitycal on the arm\'s computer first.'
                                         if need == 'gravity_compensation' else ''))
    return main, files, group, good[group], g


def standard_gravity(g):
    """True if the gravity calibration is the file libbarrett comes with (arms/wam4, arms/wam7), not the arm's own."""
    mus = np.array(g['gravity_compensation']['mus'], float)
    for name in ('wam4', 'wam7'):
        try:
            a = Arm(name)
        except (OSError, KeyError):
            continue
        if a.gravity.mu.shape == mus.shape and np.allclose(a.gravity.mu, mus, atol=1e-9):
            return True
    return False


def remarks(g, dof):
    """What a person should know about this configuration before the arm moves."""
    out = []
    if standard_gravity(g):
        out.append("The gravity calibration is the one libbarrett comes with, not this arm's. On the arm's computer run\n"
                   'bt-wam-zerocal, then bt-wam-gravitycal, then make this folder again.')
    vel = g.get('joint_velocity_control')
    if isinstance(vel, list) and isinstance(vel[0], dict) and float(vel[0]['kp'][2]) > 9.5:
        out.append("J3's velocity gain (joint_velocity_control, kp, third number) is %g. On slax, J3 shook at 13.7 Hz in the\n"
                   'excitation run with 18, and not with 9. Only that run uses this gain. If J3 shakes, stop, set 9 in the\n'
                   "arm's own file, and run again." % float(vel[0]['kp'][2]))
    if dof == 7 and min(g['joint_position_control']['kp'][4:6]) < 10:
        out.append('The wrist\'s position gains are low (kp %s). On slax, with 5 on J5 and J6, only one motor of their\n'
                   'differential turned under load. The wrist tests need more (slax: 20, 10, 8).' % words(g['joint_position_control']['kp'][4:]))
    return out


# --- wam new, wam config ---------------------------------------------------------

def tool_text(v):
    return ('# what is on the flange; its centre of mass is from the middle of the flange, z pointing out\n'
            'mass = %.6g      # kg\ncom_x = %.6g     # m\ncom_y = %.6g     # m\ncom_z = %.6g     # m\n' % tuple(v))


def cmd_new(a):
    name = a.name
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name):
        stop('The name goes into file names: letters, digits and _ only, starting with a letter.')
    if not os.environ.get('WAM_SIM_ARMS') and os.path.basename(ROOT) == 'data':
        stop('The simulator is installed without its repository, so say where your arms are kept: set WAM_SIM_ARMS to a\n'
             'folder of yours, e.g. export WAM_SIM_ARMS=$HOME/wam-arms. To run the experiments, clone the repository.')
    folder = os.path.join(ARMS, name)
    if os.path.exists(folder):
        stop('%s exists; nothing was changed. Take another name, or record a changed configuration with\n'
             '  wam config %s --config %s' % (show(folder), name, a.config))
    main, files, group, dof, g = read_config(a.config, a.group)
    if a.tool and a.tool[0] <= 0:
        stop('--tool: the mass must be more than 0 kg. Leave --tool out for a bare flange.')
    today = datetime.date.today().isoformat()
    spec = dict(description=a.description or '%d-DOF WAM, %s force/torque sensor' % (dof, 'with a' if a.sensor else 'no'),
                config='config/' + os.path.basename(main), group=group, sensor=bool(a.sensor), borrow='slax')
    std = Arm('wam%d' % dof).spec.get('ranges')
    if std:
        spec['ranges'] = std
    sources = dict(config='%s, %s' % (home(main), today))
    os.makedirs(ARMS, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix='.%s_' % name, dir=ARMS)
    try:
        copy_config(files, os.path.join(tmp, 'config'))
        os.makedirs(os.path.join(tmp, 'logs'))
        if a.tool:
            with open(os.path.join(tmp, 'tool.conf'), 'w') as f:
                f.write(tool_text(a.tool))
            spec['tool'] = 'tool.conf'
            sources['tool'] = 'wam new --tool, ' + today
        if a.sensor:
            shutil.copy(os.path.join(arm_dir('slax'), 'ft.json'), tmp)
            sources['ft.json'] = 'borrowed from slax, ' + today
        spec['sources'] = sources
        with open(os.path.join(tmp, 'arm.json'), 'w') as f:
            f.write(dumps(spec))
        libconfig.read(os.path.join(tmp, spec['config']))          # the copy can be read on its own
        os.chmod(tmp, 0o755)
        os.rename(tmp, folder)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print('Read %s: %s, a %d-DOF WAM.' % (main, group, dof))
    print('Made %s:' % show(folder))
    for n in ['arm.json'] + ['config/' + n for n in files] + (['tool.conf'] if a.tool else []) + (['ft.json   (noise and delay of slax\'s sensor, until you measure yours)'] if a.sensor else []):
        print('  ' + n)
    print("  logs/   (empty; the arm's logs go here)")
    print('\nTaken from it: the gains, limits, motor ratios, kinematics and gravity calibration.')
    print("Not known yet: the arm's own links, friction and torque unit. Until they are measured the simulator uses\n"
          "Barrett's catalogue for the links and slax's friction.")
    print('Force/torque sensor: %s' % ('yes.' if a.sensor else 'no. If the arm has one: wam set %s sensor yes' % name))
    print('On the flange: %s' % ('%g kg.' % a.tool[0] if a.tool else 'nothing. If there is a tool, weigh it and run  wam set %s tool KG X Y Z\n'
          '(kg, and its centre of mass in m from the middle of the flange, z out). The fit needs it.' % name))
    notes = remarks(g, dof)
    if notes:
        print('\nBefore the arm moves:')
        for r in notes:
            print('- ' + r.replace('\n', '\n  '))
    print('\nNext:  wam status %s' % name)


def cmd_config(a):
    folder = arm_dir(a.name)
    arm = Arm(a.name)
    main, files, group, dof, g = read_config(a.config, a.group or arm.spec['group'])
    to = os.path.join(folder, 'config_now')
    if os.path.exists(to):
        os.makedirs(os.path.join(folder, 'old'), exist_ok=True)
        was = os.path.join(folder, 'old', 'config_now_' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
        os.rename(to, was)
        print('The last one is in %s' % show(was))
    copy_config(files, to)
    write_arm(folder, dict(config_now='config_now/' + os.path.basename(main)), 'wam config, ' + home(main))
    now = Arm(a.name, now=True)
    for label, x, y in (('kp', arm.kp, now.kp), ('kd', arm.kd, now.kd), ('ki', arm.ki, now.ki), ('torque limit', arm.u_limit, now.u_limit),
                        ('gravity', arm.gravity.mu, now.gravity.mu)):
        if np.array_equal(x, y):
            print('  %-13s the same' % label)
        elif label == 'gravity':
            print('  %-13s a new calibration' % label)
        else:
            print('  %-13s %s  ->  %s' % (label, words(x), words(y)))
    print('The experiment files and check.py use these from now on; make them again. The fitted model keeps the configuration\n'
          'it was fitted with (%s).' % arm.spec['config'])
    for r in remarks(g, dof):
        print('- ' + r.replace('\n', '\n  '))


# --- wam set ------------------------------------------------------------------------

def cmd_set(a):
    folder = arm_dir(a.name)
    arm = Arm(a.name)
    if a.key is None:
        for key, size, unit, what, where in KEYS:
            print('%-15s %s%s\n%s now: %s' % (key, what, ' (%s)' % unit if unit else '', ' ' * 15,
                                             words(arm.spec[key]) if key in arm.spec else 'not set'))
        return
    if a.key not in SIZES:
        stop('No value called %s. There is: %s' % (a.key, ', '.join(SIZES)))
    size, v = SIZES[a.key], a.value
    if a.default:
        return write_arm(folder, {a.key: None})
    if not v:
        print('%s: %s' % (a.key, words(arm.spec[a.key]) if a.key in arm.spec else 'not set'))
        return
    if a.key == 'tool':
        if len(v) == 4:
            x = numbers(v)
            if x[0] <= 0 or max(abs(t) for t in x[1:]) > 1.0:
                stop('tool: kg, then X Y Z in m from the middle of the flange, e.g. wam set %s tool 0.9 0 0 0.05\n'
                     'For a bare flange: wam set %s tool --default' % (a.name, a.name))
            keep(folder, 'tool.conf')
            with open(os.path.join(folder, 'tool.conf'), 'w') as f:
                f.write(tool_text(x))
            if arm.spec.get('tool') == 'tool.conf':
                print('%s: %.4g kg at %s m' % (show(os.path.join(folder, 'tool.conf')), x[0], words(x[1:])))
            else:
                write_arm(folder, dict(tool='tool.conf'))
            if arm.fit is not None:
                print('The fit holds the tool it was made with. If you changed the tool, run the excitation and the fit again. If only\n'
                      'its numbers were wrong, run:  python -m wam_sim.complete %s' % a.name)
            return
        if len(v) != 1:
            stop('tool: four numbers (kg, then X Y Z in m from the middle of the flange), or one file')
        size = 'file'
    if size == 'file':
        if len(v) != 1 or not os.path.exists(os.path.join(folder, v[0])):
            stop('%s: one file, named from %s; %s is not there' % (a.key, show(folder), ' '.join(v)))
        new = v[0]
    elif size == 'files':
        gone = [x for x in v if not os.path.exists(os.path.join(folder, x))]
        if gone:
            stop('%s: files named from %s; not there: %s' % (a.key, show(folder), ' '.join(gone)))
        new = list(v)
    elif size == 'text':
        new = ' '.join(v)
        if a.key == 'borrow':
            arm_dir(new)
    elif size == 'flag':
        if v[0].lower() not in ('yes', 'no', 'true', 'false'):
            stop('%s: yes or no' % a.key)
        new = v[0].lower() in ('yes', 'true')
        ft = os.path.join(folder, 'ft.json')
        if new and not os.path.exists(ft):
            shutil.copy(os.path.join(arm_dir('slax'), 'ft.json'), ft)
            print('%s: noise and delay borrowed from slax\'s sensor' % show(ft))
    elif size == 'group':
        try:
            new = json.loads(' '.join(v))
        except ValueError:
            new = None
        if not isinstance(new, dict):
            stop('%s holds several values: give them as JSON in quotes, or edit %s' % (a.key, show(os.path.join(folder, 'arm.json'))))
    else:
        new = numbers(v)
        sizes = size if isinstance(size, tuple) else (arm.dof if size == 'dof' else size,)
        if len(new) not in sizes:
            stop('%s: %s number%s, one per joint or motor' % (a.key, ' or '.join(map(str, sizes)), '' if sizes == (1,) else 's')
                 if sizes != (1,) else '%s: one number' % a.key)
        new = new[0] if len(new) == 1 else new
        low = np.min(new)
        if a.key in ('torque_unit', 'joint_gain', 'stiffness') and low <= 0 or a.key in ('damping_ratio', 'motor_rotor', 'wrist_rotor', 'cogging_scale') and low < 0:
            stop('%s: must be positive' % a.key)
    write_arm(folder, {a.key: new})
    if a.key == 'torque_unit' and arm.fit is not None:
        print('The links are solved anew for it. Run:  python -m wam_sim.complete %s' % a.name)


def numbers(v):
    try:
        x = [float(t) for t in v]
    except ValueError:
        stop('Numbers expected, got: %s' % ' '.join(v))
    if not np.isfinite(x).all():
        stop('Numbers expected, got: %s' % ' '.join(v))
    return x


# --- wam fit ------------------------------------------------------------------------

def excitation_logs(folder, name):
    """The runs to fit: NAME_excite_1.dat, _2 ... in the arm's logs."""
    return [f for f in sorted(glob.glob(os.path.join(folder, 'logs', '%s_excite_*.dat' % name)))
            if re.fullmatch(r'\d+', f[:-4].rsplit('_', 1)[1])]


def run_length(path):
    """Seconds in a log, or why it cannot be used."""
    try:
        with open(path) as f:
            rows = [x for x in (line.split() for line in f) if x]
        n = len(rows[0])
        t = [float(rows[0][0]), float(rows[-1][0])]
    except (ValueError, IndexError):
        return 'not a log of wam_excitation'
    if n != 9 and (n - 1) % 3 and (n - 11) % 3:
        return '%d columns; a log has 9 (t q1-q4 tau1-tau4) or t q dq tau of every joint' % n
    if len(rows[-1]) != n:
        return 'its last line is cut off: copy it again'
    return t[1] - t[0]


def gravity_ratio(arm):
    """The fitted gravity torque of J2-J4 over the catalogue's (links, wrist and tool): an estimate of commanded over
    real torque, as good as the catalogue's masses and the tool's."""
    from . import complete, mjcf, regressor
    q = complete.states()[0]
    z = np.zeros_like(q)
    fit = complete.fit_torque(arm, q, z, z)
    links = [complete.to_delta(b['m'], b['c'], b['I']) for b in arm.catalogue[:4]]
    links[3] = links[3] + complete.distal(arm, mjcf.tool_body(arm))
    cat = regressor.W_rb(q, z, z) @ np.load(complete.K_RB_FILE) @ np.concatenate(links)
    return float((fit[:, 1:] * cat[:, 1:]).sum() / (cat[:, 1:] ** 2).sum())


def python(*args, where=ROOT):
    """Run a script of the repository with this Python, showing the command."""
    print('\n$ python %s%s' % (' '.join(args), '' if where == ROOT else '      (in %s)' % show(where)), flush=True)
    r = subprocess.run([sys.executable] + list(args), cwd=where,
                       env=dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT] + os.environ.get('PYTHONPATH', '').split(os.pathsep)).rstrip(os.pathsep)))
    if r.returncode:
        stop('That command failed; see above.')


def cmd_fit(a):
    need_clone()
    folder = arm_dir(a.name)
    try:
        import cvxpy  # noqa: F401
    except ImportError:
        stop('The fit needs a few more packages:  pip install -e ".[fit]"   (in %s)' % ROOT)
    logs = [os.path.abspath(f) for f in a.logs] or excitation_logs(folder, a.name)
    if not logs:
        stop('No excitation runs in %s. They are called %s_excite_1.dat, _2, _3.\nwam status %s shows the command for the arm.' % (
            show(os.path.join(folder, 'logs')), a.name, a.name))
    for f in logs:
        s = run_length(f) if os.path.exists(f) else 'not there'
        if isinstance(s, str):
            stop('%s: %s' % (show(f), s))
        if s < 55.0:
            stop('%s: only %.0f s, so the run stopped early. Repeat it on the arm, or move the file away.' % (show(f), s))
        print('%s: %.0f s' % (show(f), s))
    if len(logs) < 3:
        print('Three runs are better than %d: their residuals should agree.' % len(logs))
    before = Arm(a.name)
    if not before.spec.get('tool'):
        print('Nothing on the flange (no "tool" in arm.json). If that is wrong, stop and set it: wam set %s tool KG X Y Z' % a.name)
    for f in ('fit.json', 'fit.h', 'links.json'):
        if keep(folder, f):
            print('The last %s is kept in %s' % (f, show(os.path.join(folder, 'old'))))
    write_arm(folder, dict(excitation=[os.path.relpath(f, folder) for f in logs]), 'wam fit')
    more = ['--cogging'] if before.cogging_file and os.path.dirname(os.path.abspath(before.cogging_file)) == os.path.abspath(folder) else []
    python('-m', 'cable_ident', 'fit', '--arm', a.name, '--zero-phase', *more, where=os.path.join(ROOT, 'ident'))
    changes = dict(fit='fit.json')
    if before.spec.get('ranges') and before.fit is None:       # the wide friction ranges were for borrowed friction
        changes['ranges'] = {k: v for k, v in before.spec['ranges'].items() if k not in ('friction', 'slip')}
    write_arm(folder, changes, 'wam fit', backup=False)
    left = np.array(json.load(open(os.path.join(folder, 'fit.json'))).get('residual', [SLAX_RESIDUAL]))
    print('\nThe fit leaves %s N m rms on J1-J4 (slax: %s).' % (words(left.mean(0).round(2)), words(SLAX_RESIDUAL)))
    if (left.mean(0) > 2.5 * SLAX_RESIDUAL).any():
        print('That is a lot more. Look for: a tool that is not in arm.json, someone touching the arm, a loose cable, a run at\n'
              'other gains than the rest.')
    unit = gravity_ratio(Arm(a.name))
    print('The fitted gravity torque is %.2f of the catalogue\'s. Commanded torque over real torque should be about that.' % unit)
    if before.spec.get('sources', {}).get('torque_unit', 'wam fit').startswith('wam fit') and (
            'torque_unit' not in before.spec or 'torque_unit' in before.spec.get('sources', {})):
        if 0.6 < unit < 1.25:
            write_arm(folder, dict(torque_unit=round(unit, 2)), 'wam fit, an estimate from the catalogue\'s weight', backup=False)
        else:
            print('That is not plausible, so torque_unit stays at %g. Check the tool and the gravity calibration.' % before.unit)
    python('-m', 'wam_sim.complete', a.name)
    check = os.path.join(folder, 'logs', '%s_excite_check.dat' % a.name)
    if os.path.exists(check):
        python('scripts/score_fast.py', '--arm', a.name, check)
    if before.fit is not None and before.spec.get('offset_add'):
        print('\noffset_add was measured against the last fit. Analyse the tour again (experiments/analyse_tour.py --write): it\n'
              'corrects the value for this one.')
    print("\nThe simulator now has this arm's links and friction:  Sim('%s')\nNext:  wam status %s" % (a.name, a.name))


# --- wam status -----------------------------------------------------------------------

def value_rows(arm, name):
    """(what, value, where it comes from) of every value the simulator uses for this arm."""
    spec, src = arm.spec, arm.spec.get('sources', {})
    conf = 'config_now' if spec.get('config_now') else 'config'
    lent = spec.get('borrow')

    def origin(key, unset='default'):
        return src.get(key, 'arm.json') if key in spec else unset

    def drive(key):                                      # what a borrowed drive gives until the arm has its own
        return 'borrowed from %s' % lent if lent and key not in spec and 'drive' not in spec else origin(key)
    today = libconfig.read(os.path.join(arm.dir, spec[conf]))[spec['group']]
    grav = "Barrett's own file: run bt-wam-gravitycal on the arm" if standard_gravity(today) else show(os.path.join(arm.dir, spec[conf]))
    mine = arm.fit is not None
    d = arm.drive or {}
    rows = [('gains kp', words(Arm(name, now=True).kp), show(os.path.join(arm.dir, spec[conf]))),
            ('gravity calibration', '', grav),
            ('tool', '%.3g kg' % arm.tool['m'] if spec.get('tool') else 'bare flange', origin('tool', 'nothing given')),
            ('links 1-4', ('fitted' + (', left %s N m' % words(np.mean(arm.fit['residual'], 0).round(2)) if 'residual' in arm.fit else ''))
             if mine else "Barrett's catalogue",
             origin('fit', 'not measured')),
            ('friction J1-J4', '', origin('fit') if mine else 'borrowed from %s' % lent if lent else 'not measured: none'),
            ('torque_unit', words(arm.unit), origin('torque_unit')),
            ('offset_add', words(arm.offset_add), origin('offset_add')),
            ('cogging', 'on' if spec.get('cogging') and arm.cogging_scale else 'off', origin('cogging', 'not measured'))]
    if 'joint_gain' in spec:
        rows.append(('joint_gain', words(np.round(arm.gain, 3)), origin('joint_gain')))
    if 'base_tilt' in spec:
        rows.append(('base_tilt', words(spec['base_tilt']), origin('base_tilt')))
    if 'drive' in spec:
        rows.append(('drive', spec['drive'], "the arm's own; Sim('%s', drive='fitted') uses it" % name))
    rows += [('stiffness J1-J4', words(d.get('stiffness', arm.stiffness)), 'in ' + spec['drive'] if 'drive' in spec else drive('stiffness')),
             ('damping_ratio', words(d.get('damping_ratio', arm.damping_ratio)), 'in ' + spec['drive'] if 'drive' in spec else drive('damping_ratio'))]
    if arm.dof == 7:
        rows += [('wrist_friction', 'on' if spec.get('wrist_friction') or d.get('wrist_friction') else 'none',
                  'in ' + spec['drive'] if 'drive' in spec else drive('wrist_friction')),
                 ('wrist_rotor', words(arm.wrist_rotor), origin('wrist_rotor', 'a guess; no script measures it'))]
    if os.path.exists(os.path.join(arm.dir, 'ft.json')):
        rows.append(('sensor noise, delay', '', src.get('ft.json', 'ft.json')))
    return rows


def session(name):
    """[(block, minutes or None, file checked ok, log or None)] of the arm's session, [] before it is made."""
    out = out_dir(name)
    path = os.path.join(out, 'session.list')
    if not os.path.exists(path):
        return []
    try:
        seen = json.load(open(os.path.join(out, 'check.json')))
    except (OSError, ValueError):
        seen = {}
    rows = []
    for b in open(path).read().split():
        if b.startswith('--'):
            continue
        txt, meta = os.path.join(out, b + '.txt'), os.path.join(out, b + '.json')
        v = seen.get(b + '.txt', {})
        ok = v.get('ok') if os.path.exists(txt) and v.get('size') == os.path.getsize(txt) and v.get('mtime') == os.path.getmtime(txt) else None
        log = os.path.join(arm_dir(name), 'logs', '%s_%s.dat' % (name, b))
        rows.append((b, json.load(open(meta)).get('duration', 0) / 60 if os.path.exists(meta) else None, ok, log if os.path.exists(log) else None))
    return rows


def cmd_status(a):
    name = a.name
    arm = Arm(name)
    spec, folder = arm.spec, show(arm.dir)
    sensor = bool(spec.get('sensor', os.path.exists(os.path.join(arm.dir, 'ft.json'))))
    print('%s: %s' % (name, spec.get('description', '')))
    print('%d joints, %s force/torque sensor. Folder: %s' % (arm.dof, 'with a' if sensor else 'no', folder))
    print('\nValues (change one: wam set %s KEY VALUE)' % name)
    for what, v, where in value_rows(arm, name):
        print('  %-20s %-42s %s' % (what, v, where))

    logs = os.path.join(arm.dir, 'logs')
    log = lambda n: os.path.join(folder, 'logs', '%s_%s.dat' % (name, n))
    runs, blocks = excitation_logs(arm.dir, name), session(name)
    fitted, fit_old = arm.fit is not None, False
    if fitted and runs:
        used = {os.path.basename(x) for x in spec.get('excitation', [])}
        fit_old = any(os.path.basename(r) not in used for r in runs)
    to_play = [b for b in blocks if not b[3]]
    unchecked = [b[0] for b in to_play if not b[2]]
    try:
        done = set(json.load(open(os.path.join(out_dir(name), 'analysed.json'))))
    except (OSError, ValueError):
        done = set()
    analysed = bool(blocks) and all(b[0] in done for b in blocks if b[3]) and len(to_play) < len(blocks)
    mass = os.path.exists(os.path.join(logs, '%s_tour_mass.dat' % name))
    unit_known = 'analyse_tour' in spec.get('sources', {}).get('torque_unit', '')
    ft = ' --ft' if sensor else ''
    prog = 'robot/build/wam_excitation '

    steps = [('excitation, 3 runs', '%d of 3' % min(len(runs), 3) if not fitted or runs else 'done', '10 min'),
             ('fit', 'new runs since the last one' if fit_old else 'done' if fitted else 'to do', ''),
             ('session files, checked', 'to do' if not blocks else 'not checked: %d' % len(unchecked) if unchecked else 'done', ''),
             ('session', '%d of %d blocks' % (len(blocks) - len(to_play), len(blocks)) if blocks else 'to do',
              '%.0f min left' % sum(b[1] or 0 for b in to_play) if blocks and to_play else '' if blocks else '2 h' if arm.dof == 4 else '3.5 h'),
             ('its analysis', 'done' if analysed else 'to do', ''),
             ('tour with a known mass', 'done' if unit_known else 'log is there' if mass else 'to do', '10 min')]
    print('\n  %-28s %-30s %s' % ('Steps', '', 'time at the arm'))
    for i, (what, state, minutes) in enumerate(steps):
        print('  %d %-26s %-30s %s' % (i + 1, what, state, minutes))
    print('After step 2 the simulator has this arm\'s links and friction. Steps 3-6 make it better.')

    on_arm, cmd, why = False, None, ''
    session_check = 'python experiments/check.py --arm %s %s' % (name, ' '.join(unchecked))
    if not fitted and len(runs) < 3:
        on_arm, cmd = True, [prog + log('excite_%d' % (len(runs) + 1))]
        why = '60 s of motion. J1-J4 sweep most of their range: clear the space, keep the E-stop in hand.'
        for r in remarks(libconfig.read(os.path.join(arm.dir, spec.get('config_now') or spec['config']))[spec['group']], arm.dof):
            why += '\n- ' + r.replace('\n', '\n  ')
    elif not fitted or fit_old:
        cmd = ['wam fit %s' % name]
    elif not blocks:
        cmd = ['python experiments/make_session.py --arm %s' % name]
    elif unchecked and to_play:
        cmd, why = [session_check], 'Every line must say ok before the arm plays a file.'
    elif to_play:
        on_arm, cmd = True, ['robot/run_session.sh %s' % name]
        why = '%d blocks. A block that has its log is skipped, so stop when you like and run it again.' % len(to_play)
    elif not analysed:
        cmd = ['python experiments/analyse_session.py --arm %s --write' % name]
    elif not mass and not unit_known:
        on_arm = True
        cmd = [prog + '--trajectory %s %s%s' % (show(os.path.join(out_dir(name), 'tour.txt')), log('tour_mass'), ft)]
        why = ('First put a known mass on the flange and check it in simulation, here 0.5 kg with its centre 0.05 m out:\n'
               '  python experiments/check.py --arm %s tour --payload 0.5 0 0 0.05' % name)
    elif not unit_known:
        bare = os.path.join(logs, 'tour_%s_session_1_tour.dat' % name)
        cmd = ['python experiments/analyse_tour.py --arm %s %s --payload %s --mass 0.5 --com 0 0 0.05 --write' % (name, show(bare), log('tour_mass'))]
        why = 'Give your own mass (kg) and place (m, from the middle of the flange, z out).'
    if cmd is None:
        print('\nEverything here is measured. What it is worth: python scripts/replay_slow.py --arm %s' % name)
        return
    print('\nNext, %s, in the repository\'s top folder:' % ("on the arm's computer" if on_arm else 'on this computer'))
    for c in cmd:
        print('  ' + c)
    if why:
        print(why)
    if on_arm:
        print("Another computer? Copy %s and %s there first, and %s back after." % (folder, show(out_dir(name)), folder + '/logs'))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='wam', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', metavar='COMMAND')
    s = sub.add_parser('new', help="make the arm's folder", description='Make arms/NAME from the configuration the arm runs with. '
                       'Nothing is overwritten.')
    s.add_argument('name', help='a short name for the arm')
    s.add_argument('--config', required=True, metavar='DIR', help="the arm's ~/.barrett or /etc/barrett, or the .conf file it runs with")
    s.add_argument('--group', help='the arm in that configuration, if it defines several: wam4 or wam7w')
    s.add_argument('--sensor', action='store_true', help="the arm has Barrett's force/torque sensor at the wrist")
    s.add_argument('--tool', type=float, nargs=4, metavar=('KG', 'X', 'Y', 'Z'),
                   help='what is on the flange: its mass and centre of mass (m, from the middle of the flange, z out)')
    s.add_argument('--description', help='one line about the arm')
    s.set_defaults(run=cmd_new)
    s = sub.add_parser('status', help='what is known, and the next step', description='Every value the simulator uses for the arm, '
                       'where it comes from, the steps done, and the next command.')
    s.add_argument('name')
    s.set_defaults(run=cmd_status)
    s = sub.add_parser('fit', help='fit the excitation runs', description='Fit the links, rotors and friction to the excitation runs, '
                       'estimate the torque unit, and write both into arms/NAME. Scores NAME_excite_check.dat if there is one.')
    s.add_argument('name')
    s.add_argument('logs', nargs='*', help='default: arms/NAME/logs/NAME_excite_1.dat, _2 ...')
    s.set_defaults(run=cmd_fit)
    s = sub.add_parser('set', help='change one value', description='Change one value of arms/NAME/arm.json. The old file is kept in arms/NAME/old. '
                       'Without VALUE: show it. Without KEY: list them all.')
    s.add_argument('name')
    s.add_argument('key', nargs='?')
    s.add_argument('value', nargs='*')
    s.add_argument('--default', action='store_true', help='remove the value, so the default is used')
    s.set_defaults(run=cmd_set)
    s = sub.add_parser('config', help="record the arm's configuration of today", description="After a change of the arm's gains or calibration: "
                       'copy its configuration to arms/NAME/config_now. The model keeps the one it was fitted with.')
    s.add_argument('name')
    s.add_argument('--config', required=True, metavar='DIR')
    s.add_argument('--group')
    s.set_defaults(run=cmd_config)
    sub.add_parser('picture', help='a figure or a video from a log', add_help=False)      # its options are wam_sim.view's
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'picture':
        from . import view
        try:
            return view.main(argv[1:], prog='wam picture') or 0
        except (FileNotFoundError, ValueError) as e:       # no such log, or columns it cannot read
            stop(str(e))
    a, rest = ap.parse_known_args(argv)
    if a.cmd is None:
        ap.print_help()
        return 0
    if rest:                                              # wam set NAME offset_add 0.1 -0.2 ...: argparse takes -0.2 for an option
        if a.cmd != 'set':
            ap.error('unrecognized: %s' % ' '.join(rest))
        words_ = [x for x in argv[argv.index('set') + 1:] if x != '--default']
        a.name, a.key, a.value = words_[0], words_[1], words_[2:]
    try:
        a.run(a)
    except FileNotFoundError as e:
        stop(str(e))
    return 0


if __name__ == '__main__':
    sys.exit(main())
