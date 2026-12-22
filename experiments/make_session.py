"""One session of the experiments, as a few batteries that robot/run_session.sh plays back to back.

    python experiments/make_session.py [--arm slax] [--level 0.8]

makes the files (make_tour.py, make_slow_tests.py, make_chirps.py), joins them into blocks
(make_battery.py), and writes experiments/out/<arm>/session.list, the blocks in the order they are played. Remove a line to leave a block out. The arm's own configuration decides what is in it: a 4-DOF arm gets no wrist files, and an arm without the
force/torque sensor is never run with --ft. What each block is for:
  1 tour           the slow tour, on 7 joints then again with the wrist moving: standing torques
  8 ladders        speed ladders on J1-J4 and on motors 2 and 3: cogging (left out once arm.json has "cogging")
  3 chirps_up      J1-J4 at two levels and one motor of the J2/J3 differential at a time, upper arm
                   vertical and forearm level: the drive's springs and damping
  5 wrist_joints   the wrist's speed ladders: with 6, the wrist's friction
  6 wrist_motors   one motor of the J5/J6 differential at a time: ladders, starts and reversals
The rest gives no value; it shows how good the model is:
  2 chirps         J1-J4 at the test pose, then the wrist's
  4 small          small loops on J1-J4 and on motors 2 and 3: the friction before it slides
  7 wrist_starts   the wrist's starts and reversals, then its small loops
  9 starts         starts and reversals on J1-J4 and motors 2 and 3 (left out once arm.json has "cogging")

Then check every block (check.py), play them on the arm's computer (robot/run_session.sh) and analyse them
(analyse_session.py). The commands are printed, and wam status <arm> shows the next one. The blocks play in one run of the program, each into its own log,
arms/<arm>/logs/<arm>_<block>.dat. Blocks whose logs exist are skipped, so a stop costs one block at
most. The tour with a known mass is not part of it: the mass has to be put on by hand (experiments/README.md).
"""
import argparse
import os
import subprocess
import sys

from common import has_sensor, out_dir
from make_battery import join

HERE = os.path.dirname(os.path.abspath(__file__))
CHIRPS = ('chirp_j1_lo', 'chirp_j1_hi', 'chirp_j2_lo', 'chirp_j2_mid', 'chirp_j3_lo', 'chirp_j4_lo', 'chirp_j4_hi')
CHIRPS_UP = tuple('chirp_up_j%d_%s' % (j, lv) for j in (1, 2, 3, 4) for lv in ('mid', 'hi')) + ('chirp_up_m2', 'chirp_up_m3')
AXES = ('j1', 'j4', 'm2', 'm3', 'j2', 'j3')
SMALL = tuple('slow_%s_C' % x for x in ('j1', 'j2', 'j3', 'j4', 'm2', 'm3'))
BLOCKS = (
    ('session_1_tour', ('tour', 'tour_wrist')),
    ('session_2_chirps', CHIRPS + ('wrist_chirp_j5', 'wrist_chirp_j6', 'wrist_chirp_j7')),
    ('session_3_chirps_up', CHIRPS_UP),
    ('session_4_small', SMALL),
    ('session_5_wrist_joints', ('slow_j5_A', 'slow_j6_A', 'slow_j7_A')),
    ('session_6_wrist_motors', ('slow_m5_A', 'slow_m6_A', 'slow_m5_B', 'slow_m6_B')),
    ('session_7_wrist_starts', ('slow_j5_B', 'slow_j6_B', 'slow_j7_B', 'slow_j5_C', 'slow_j6_C', 'slow_j7_C')),
)
LADDERS = ('session_8_ladders', tuple('slow_%s_A' % x for x in AXES))
STARTS = ('session_9_starts', tuple('slow_%s_B' % x for x in AXES))
WRIST = ('tour_wrist', 'wrist_chirp_j5', 'wrist_chirp_j6', 'wrist_chirp_j7') + tuple(
    'slow_%s_%s' % (x, k) for x in ('j5', 'j6', 'j7', 'm5', 'm6') for k in 'ABC')
GIVES = {'session_1_tour': 'offset_add', 'session_8_ladders': 'cogging', 'session_3_chirps_up': 'stiffness, damping_ratio',
         'session_5_wrist_joints': 'wrist_friction, with 6', 'session_6_wrist_motors': 'wrist_friction, with 5'}


def blocks(arm):
    """[(block, files)] for this arm (wam_sim.arm.Arm), in the order they are played."""
    b = BLOCKS
    if 'cogging' not in arm.spec:                          # no slow tests of J1-J4 yet: first what gives a value, then the rest
        by = dict(BLOCKS)
        order = ['session_1_tour', LADDERS[0], 'session_3_chirps_up', 'session_5_wrist_joints', 'session_6_wrist_motors',
                 'session_2_chirps', 'session_4_small', 'session_7_wrist_starts', STARTS[0]]
        by.update([LADDERS, STARTS])
        b = [(n, by[n]) for n in order]
    if arm.dof < 7:
        b = [(n, tuple(f for f in files if f not in WRIST)) for n, files in b]
    return [(n, files) for n, files in b if files]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--level', type=float, default=1.0, help='scale the chirps\' torque, if check.py flags a chirp block (default 1)')
    a = ap.parse_args()
    from wam_sim.arm import Arm
    from wam_sim.cli import show
    arm = Arm(a.arm)
    sensor, made = has_sensor(arm), blocks(arm)
    wanted = {f for _, files in made for f in files}
    cmds = [['make_tour.py'], ['make_slow_tests.py', '--small'], ['make_chirps.py', '--level', '%g' % a.level]]
    if arm.dof == 7:
        cmds += [['make_tour.py', '--wrist'], ['make_slow_tests.py', '--wrist']]
    if 'slow_j1_A' in wanted:
        cmds += [['make_slow_tests.py']]
    for cmd in cmds:
        subprocess.run([sys.executable, os.path.join(HERE, cmd[0]), '--arm', a.arm] + cmd[1:], check=True, stdout=subprocess.DEVNULL)
    out = out_dir(a.arm)
    total = 0.0
    print('%-24s %5s   %s' % ('block', 'min', 'gives'))
    for name, files in made:
        T, runs, nj = join(a.arm, name, files)
        total += T
        print('%-24s %5.1f   %s' % (name, T / 60, GIVES.get(name, '(shows how good the model is)')))
    with open(os.path.join(out, 'session.list'), 'w') as f:
        f.write('\n'.join(([] if sensor else ['--no-ft']) + [name for name, _ in made]) + '\n')
    print('%.0f min of motion in %d blocks, for %d joints, %s the force/torque sensor. To leave a block out, remove its line in\n%s.' % (
        total / 60, len(made), arm.dof, 'with' if sensor else 'without', show(os.path.join(out, 'session.list'))))
    print('\nBefore the arm:\n  python experiments/check.py --arm %s %s' % (a.arm, ' '.join(n for n, _ in made)))
    print('On the arm\'s computer:\n  robot/run_session.sh %s' % a.arm)
    print('Afterwards:\n  python experiments/analyse_session.py --arm %s --write' % a.arm)


if __name__ == '__main__':
    main()
