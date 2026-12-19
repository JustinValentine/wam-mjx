"""The arms, one folder each in arms/<name>/ (WAM_SIM_ARMS moves it). From its
arm.json: the libbarrett configuration, and under "excitation" the excitation
logs to fit (paths relative to the arm's folder). Optional "bags": teleop
recordings (ROS bags in CABLE_IDENT_BAGS) whose self-driven moves are added to
the fit; the simulator's arm needs none."""
import json
import os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
ARMS_DIR = os.environ.get('WAM_SIM_ARMS', os.path.join(REPO, 'arms'))
BAGS = os.environ.get('CABLE_IDENT_BAGS', os.path.join(REPO, 'teleop_logs'))


def _arm(name):
    d = os.path.join(ARMS_DIR, name)
    spec = json.load(open(os.path.join(d, 'arm.json')))
    logs = [os.path.join(d, p) for p in spec.get('excitation', [])]
    return dict(robot=name, dir=d,
                config=os.path.join(d, spec['config']), group=spec.get('group', 'wam7w'), dof=int(spec.get('dof', 7)),
                topic=spec.get('topic', '/follower/joint_states'),
                excitation=[p for p in logs if os.path.exists(p)],          # the listed logs that are here
                missing=[p for p in logs if not os.path.exists(p)],
                bags=spec.get('bags', []),
                header='fit.h', namespace='cable_params_%s' % name.replace('-', '_'))


ARMS = {n: _arm(n) for n in sorted(os.listdir(ARMS_DIR)) if os.path.exists(os.path.join(ARMS_DIR, n, 'arm.json'))}
