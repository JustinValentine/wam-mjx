"""One session of the newer experiments, as a few batteries that robot/run_session.sh plays back to back.

    python experiments/make_session.py [--arm slax]

makes the files (make_tour.py, make_slow_tests.py, make_chirps.py), joins them into the blocks
below (make_battery.py), and writes experiments/out/<arm>/session.list, the blocks in order.
Needs a 7-DOF arm. The blocks, most wanted first after the gentle one:
  1 tour           the slow tour, then again with the wrist moving
  2 chirps         J1-J4 at the test pose, then the wrist's
  3 chirps_up      J1-J4 at two levels and one motor of the J2/J3 differential at a time, at the
                   second pose (upper arm vertical, forearm level)
  4 small          small loops on J1-J4 and on motors 2 and 3: the friction before it slides
  5 wrist_joints   the wrist's speed ladders
  6 wrist_motors   one motor of the J5/J6 differential at a time: ladders, starts and reversals
  7 wrist_starts   the wrist's starts and reversals, then its small loops
Check every block before it goes to the arm:

    python experiments/check.py --arm slax session_1_tour session_2_chirps session_3_chirps_up session_4_small session_5_wrist_joints session_6_wrist_motors session_7_wrist_starts

On the arm's computer, from the repository's top folder:

    robot/run_session.sh slax

The blocks play back to back in one run of the program (one Shift-Activate, Enter and Shift-Idle),
each into its own log, arms/<arm>/logs/<arm>_<block>.dat. Blocks whose logs exist are skipped, so a
stop costs one block at most. This script prints the
commands that cut the logs and analyse them. The tour with a known mass is not part of it: the mass
has to be put on by hand (experiments/README.md).
"""
import argparse
import os
import subprocess
import sys

from common import out_dir
from make_battery import join

HERE = os.path.dirname(os.path.abspath(__file__))
CHIRPS = ('chirp_j1_lo', 'chirp_j1_hi', 'chirp_j2_lo', 'chirp_j2_mid', 'chirp_j3_lo', 'chirp_j4_lo', 'chirp_j4_hi')
CHIRPS_UP = tuple('chirp_up_j%d_%s' % (j, lv) for j in (1, 2, 3, 4) for lv in ('mid', 'hi')) + ('chirp_up_m2', 'chirp_up_m3')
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', default='slax')
    a = ap.parse_args()
    for cmd in (['make_tour.py'], ['make_tour.py', '--wrist'], ['make_slow_tests.py', '--wrist'],
                ['make_slow_tests.py', '--small'], ['make_chirps.py']):
        subprocess.run([sys.executable, os.path.join(HERE, cmd[0]), '--arm', a.arm] + cmd[1:], check=True,
                       stdout=subprocess.DEVNULL)
    out = out_dir(a.arm)
    total = 0.0
    for name, files in BLOCKS:
        T, runs, nj = join(a.arm, name, files)
        total += T
        print('%-24s %5.1f min   %s' % (name, T / 60, ' '.join(files)))
    with open(os.path.join(out, 'session.list'), 'w') as f:
        f.write('\n'.join(name for name, _ in BLOCKS) + '\n')
    print('%.0f min of motion in %d blocks.' % (total / 60, len(BLOCKS)))
    arm, L = a.arm, 'arms/%s/logs' % a.arm
    print('\nBefore the arm:\n  python experiments/check.py --arm %s %s' % (arm, ' '.join(n for n, _ in BLOCKS)))
    print('On the arm\'s computer:\n  robot/run_session.sh %s' % arm)
    print('Afterwards:')
    for name, _ in BLOCKS:
        print('  python experiments/split_battery.py --arm %s %s %s/%s_%s.dat' % (arm, name, L, arm, name))
    s = lambda f, b: '%s/%s_%s_%s.dat' % (L, f, arm, b)
    print('  python experiments/analyse_tour.py --arm %s %s' % (arm, s('tour', 'session_1_tour')))
    print('  python experiments/analyse_tour.py --arm %s %s --file tour_wrist' % (arm, s('tour_wrist', 'session_1_tour')))
    print('  python experiments/analyse_wrist.py --arm %s %s %s' % (
        arm, ' '.join(s('slow_%s_A' % x, 'session_5_wrist_joints') for x in ('j5', 'j6', 'j7')),
        ' '.join(s('slow_%s_A' % x, 'session_6_wrist_motors') for x in ('m5', 'm6'))))
    print('  python experiments/analyse_small.py --arm %s %s %s' % (
        arm, ' '.join(s(c, 'session_4_small') for c in SMALL),
        ' '.join(s('slow_%s_C' % x, 'session_7_wrist_starts') for x in ('j5', 'j6', 'j7'))))
    for c, b in [(c, 'session_2_chirps') for c in CHIRPS] + [(c, 'session_3_chirps_up') for c in CHIRPS_UP]:
        print('  python experiments/analyse_link.py --arm %s %s %s --fit' % (arm, s(c, b), c))

if __name__ == '__main__':
    main()
