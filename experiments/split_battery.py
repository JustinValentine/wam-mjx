"""Cut a battery's log into one log per file, timed from that file's start, for the analyses.

    python experiments/split_battery.py [--arm slax] BATTERY LOG
    python experiments/split_battery.py chirps logs/chirps_1211.dat

reads experiments/out/<arm>/BATTERY.json and writes LOG's folder/<file>_<LOG name>.dat; a file the
log does not finish is skipped.
"""
import argparse
import json
import os

import numpy as np

from common import out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('battery')
    ap.add_argument('log')
    ap.add_argument('--arm', default='slax')
    a = ap.parse_args()
    runs = json.load(open(os.path.join(out_dir(a.arm), a.battery + '.json')))['runs']
    x = np.loadtxt(a.log)
    t = x[:, 0]
    stem = os.path.splitext(os.path.basename(a.log))[0]
    for r in runs:
        k = (t >= r['t0'] - 1e-6) & (t <= r['t0'] + r['duration'] + 1e-6)
        if not k.any() or t[-1] < r['t0'] + r['duration'] - 0.01:
            print('%-14s not finished in this log; skipped' % r['name'])
            continue
        b = x[k].copy()
        b[:, 0] -= r['t0']
        out = os.path.join(os.path.dirname(os.path.abspath(a.log)), '%s_%s.dat' % (r['name'], stem))
        np.savetxt(out, b, fmt='%.15g')
        print('%-14s %6d rows -> %s' % (r['name'], len(b), out))


if __name__ == '__main__':
    main()
