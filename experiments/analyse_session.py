"""Cut a session's logs (make_session.py, robot/run_session.sh) and run the analyses on them.

    python experiments/analyse_session.py [--arm slax] [--write] [--checks]

Each command is printed before it runs, so any of them can be run again alone. Blocks without a log are
passed over.
  --write    put the results into the arm's arm.json: cogging, offset_add, wrist_friction (7 joints),
             stiffness and damping_ratio. Before and after are printed, the old file is kept.
  --checks   also what gives no value but shows how good the model is: the other chirps, the small
             loops, and the simulator against every slow test
The springs come from the chirps with the most torque over the friction, chirp_up_j1_hi to chirp_up_j4_hi:
by the force sensor (analyse_link.py) if the arm has one, else by the motors alone (analyse_chirp.py).
That takes about 4 min a joint, the rest a few minutes.
"""
import argparse
import json
import os
import subprocess
import sys

from common import ROOT, has_sensor, out_dir

SPRINGS_FROM = tuple('chirp_up_j%d_hi' % j for j in (3, 4, 1, 2))     # J3 before J1 and J4 before J2: at this pose they are coupled


def commands(arm, made, sensor, write, checks):
    """The analyses for the blocks that have a log. made: {block: files}. Returns [(title, script, arguments)]."""
    logs = os.path.join(arm.dir, 'logs')
    logs = os.path.relpath(logs, ROOT) if os.path.abspath(logs).startswith(ROOT + os.sep) else logs
    block = {f: b for b, files in made.items() for f in files}
    log = lambda f: '%s/%s_%s_%s.dat' % (logs, f, arm.name, block[f])
    w = ['--write'] if write else []
    out = [('one log per file', 'experiments/split_battery.py', [b, '%s/%s_%s.dat' % (logs, arm.name, b)]) for b in made]
    if all('slow_%s_A' % x in block for x in ('j1', 'j4', 'm2', 'm3')):
        out.append(('cogging', 'experiments/fit_cogging.py', w))
    if 'tour' in block:
        out.append(('standing torques and friction', 'experiments/analyse_tour.py', [log('tour')] + w))
    if 'tour_wrist' in block:
        out.append(('the same with the wrist moving', 'experiments/analyse_tour.py', [log('tour_wrist'), '--file', 'tour_wrist']))
    wrist = ['slow_%s_A' % x for x in ('j5', 'j6', 'j7', 'm5', 'm6')]
    if all(f in block for f in wrist):
        out.append(('wrist friction', 'experiments/analyse_wrist.py', [log(f) for f in wrist] + w))
    chirp = 'experiments/analyse_%s.py' % ('link' if sensor else 'chirp')
    for f in SPRINGS_FROM:
        if f in block:
            out.append(('spring and damping of J%s' % f[10], chirp, [log(f), f, '--fit'] + w))
    if checks:
        out += [('check: ' + f, chirp, [log(f), f]) for f in block if 'chirp' in f and not f.startswith('wrist') and f not in SPRINGS_FROM]
        out += [('check: small loops', 'experiments/analyse_small.py', [log(f)]) for f in block if f.endswith('_C')]
        if any(f.startswith('slow_') for f in block):
            out.append(('check: the simulator against every slow test', 'scripts/replay_slow.py', []))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', default='slax')
    ap.add_argument('--write', action='store_true')
    ap.add_argument('--checks', action='store_true')
    a = ap.parse_args()
    from wam_sim.arm import Arm
    arm, out = Arm(a.arm), out_dir(a.arm)
    path = os.path.join(out, 'session.list')
    if not os.path.exists(path):
        sys.exit('no session yet: python experiments/make_session.py --arm %s' % a.arm)
    names = [b for b in open(path).read().split() if not b.startswith('--')]
    made = {b: [r['name'] for r in json.load(open(os.path.join(out, b + '.json')))['runs']] for b in names
            if os.path.exists(os.path.join(arm.dir, 'logs', '%s_%s.dat' % (a.arm, b)))}
    if not made:
        sys.exit('no logs of the session in %s: robot/run_session.sh %s makes them, on the arm\'s computer' % (os.path.join(arm.dir, 'logs'), a.arm))
    failed = []
    for title, script, args in commands(arm, made, has_sensor(arm), a.write, a.checks):
        cmd = [script, '--arm', a.arm] + args
        print('\n== %s\n$ python %s' % (title, ' '.join(cmd)), flush=True)
        if subprocess.run([sys.executable] + cmd, cwd=ROOT).returncode:
            failed.append(' '.join(cmd))
    if a.write:
        with open(os.path.join(out, 'analysed.json'), 'w') as f:
            json.dump(sorted(made), f)
    print('\nblocks analysed: %s' % ' '.join(made))
    if failed:
        sys.exit('failed: %s' % '\n        '.join(failed))


if __name__ == '__main__':
    main()
