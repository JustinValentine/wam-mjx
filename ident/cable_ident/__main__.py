"""python -m cable_ident {fit,cv,ablate,hysteresis,design} --arm NAME     (NAME: a folder in arms/)

  fit         fit on the arm's excitation logs (and teleop bags' self-driven
              segments, if it lists any); write arms/NAME/fit.json and fit.h
  cv          leave-one-session-out over teleop bags (needs bags)
  ablate      the cv for the model's variants (needs bags)
  hysteresis  friction after reversals vs displacement and vs time
              (rate independence of the cable drive's friction)
  design      a new excitation trajectory (cable_ident.design)
"""
import argparse
import os
import sys
import warnings

import numpy as np

from . import arms, data, export, features as F, ident, model as M
from .pipeline import fit_blocks, load, run_cv, score, session, take_cogging_out

warnings.filterwarnings('ignore', module='cvxpy')


def fmt(v):
    return '[' + ' '.join('%5.2f' % x for x in v) + ']'


def cmd_fit(a):
    if arms.ARMS[a.arm]['missing']:
        sys.exit('missing excitation logs (arm.json "excitation"): %s' % ' '.join(arms.ARMS[a.arm]['missing']))
    arm, exc, segs = load(a.arm, bags=not a.no_bags, zero_phase=a.zero_phase)
    if not exc:
        sys.exit('%s lists no excitation logs (arm.json "excitation")' % a.arm)
    if a.cogging:
        if not arm['cogging']:
            sys.exit('%s has no measured cogging (arm.json "cogging"): experiments/fit_cogging.py' % a.arm)
        take_cogging_out(arm, exc)
    spec = F.Spec('cable')
    res = ident.identify(fit_blocks(spec, exc, segs, a.exc_weight), F.labels(spec))
    th = res['theta']
    print('physically consistent: smallest pseudo-inertia eigenvalue per link', np.round(res['min_eig'], 5))
    print('link masses (kg)', np.round(res['masses'], 2))
    ex = [F.rms(y - G @ th) for G, y in (F.columns(s, spec) for s in exc)]
    print('excitation residual (Nm, 10 Hz):', ' '.join(fmt(e) for e in ex))
    if segs:
        r, m = score(th, spec, segs)
        print('self-driven segments (in-sample) rms', fmt(r), '|mean|', fmt(m))
    note = ('Data: %s; %d self-driven teleop segments (%.0f s) from %s.\n'
            'Model: %s; physically consistent rigid body, passive cable friction (fit on 10 Hz-filtered\n'
            'torques with %s).' % (
                ', '.join(os.path.basename(p) for p in arm['excitation']), len(segs), sum(s.seconds for s in segs),
                ', '.join(sorted(set(session(s) for s in segs))) or 'none', spec,
                'zero-phase velocity and acceleration' if a.zero_phase else 'the controller\'s velocity and acceleration chain'))
    out = os.path.join(a.out_dir or arm['dir'], arm['header'])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        f.write(export.header(a.arm, spec, th, F.labels(spec), arm['namespace'], note))
    export.record(os.path.splitext(out)[0] + '.json', arm=a.arm, spec=repr(spec), labels=F.labels(spec), theta=th,
                  delta=res['delta'], min_eig=res['min_eig'], excitation=[os.path.relpath(p, arm['dir']) for p in arm['excitation']],  # relative to the arm's folder
                  segments=[s.name for s in segs], residual=[e.tolist() for e in ex], zero_phase=a.zero_phase, cogging=a.cogging)      # N m rms per run, J1-J4
    print('wrote', out)


def cmd_cv(a):
    arm, exc, segs = load(a.arm)
    spec = F.Spec('cable')
    for use_bags in (False, True):
        r, m, ex = run_cv(spec, exc, segs, a.exc_weight, use_bags)
        print('train on %-22s held-out sessions rms %s |mean| %s ; excitation %s' % (
            'excitation + other sessions' if use_bags else 'excitation only', fmt(r), fmt(m), fmt(ex)))


ABLATIONS = [
    # (label, spec, fit kwargs, use bags, wrist correction)
    ('viscous only, inertia x0.25, OLS (prior WAM work)', F.Spec('viscous', 0.25, False, False), dict(constrained=False), False, False),
    ('Coulomb tanh, LMI (Sousa & Cortesao)', F.Spec('joint_coulomb', 1.0, False, False), dict(prior=None, smooth=0), False, False),
    ('joint-space Jenkins, LMI', F.Spec('joint_jenkins', 1.0, True, True), {}, False, True),
    ('motor-space Jenkins, LMI', F.Spec('motor_jenkins', 1.0, True, True), {}, False, True),
    ('cable (motor + J2/J3 Jenkins), LMI', F.Spec('cable', 1.0, True, True), {}, False, True),
    ('cable, OLS (no LMI, no sign constraints)', F.Spec('cable', 1.0, True, True), dict(constrained=False), False, True),
    ('cable, no wrist-gravity correction', F.Spec('cable', 1.0, True, True), {}, False, False),
    ('cable, no inertia in the model', F.Spec('cable', 0.0, True, True), {}, False, True),
    ('cable + teleop-region data (proposed)', F.Spec('cable', 1.0, True, True), {}, True, True),
]


def cmd_ablate(a):
    arm, exc, segs = load(a.arm)
    print('leave-one-session-out on the self-driven segments (Nm rms, J1-J4, 10 Hz):')
    for label, spec, kw, use_bags, wrist in ABLATIONS:
        try:
            r, m, ex = run_cv(spec, exc, segs, a.exc_weight, use_bags, wrist, **kw)
            print('  %-52s %s |mean| %s  exc %s' % (label, fmt(r), fmt(m), fmt(ex)), flush=True)
        except Exception as e:  # report and go on
            print('  %-52s failed: %s' % (label, e))


def cmd_hysteresis(a):
    from .hysteresis import report
    arm, exc, segs = load(a.arm, bags=False)
    report(exc[0])


def main(argv=None):
    p = argparse.ArgumentParser(prog='cable_ident', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('fit', 'cv', 'ablate', 'hysteresis'):
        s = sub.add_parser(name)
        s.add_argument('--arm', required=True, choices=sorted(arms.ARMS))
        s.add_argument('--exc-weight', type=float, default=1.0,
                       help="the excitation's total weight relative to the teleop segments' (default 1)")
        if name == 'fit':
            s.add_argument('--cogging', action='store_true', help="take the measured cogging out of the runs first")
            s.add_argument('--zero-phase', action='store_true', help="velocity and acceleration without the controller's delay")
            s.add_argument('--no-bags', action='store_true', help='excitation only')
            s.add_argument('--out-dir', help="default: the arm's folder")
    from . import design
    design.add_parser(sub)
    a = p.parse_args(argv)
    if a.cmd == 'design':
        return design.main(a)
    return {'fit': cmd_fit, 'cv': cmd_cv, 'ablate': cmd_ablate, 'hysteresis': cmd_hysteresis}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
