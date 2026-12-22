"""The arms, one folder each in arms/<name>/ (WAM_SIM_ARMS moves it). From its
arm.json: the libbarrett configuration, and under "excitation" the excitation
logs to fit (paths relative to the arm's folder). Optional "bags": teleop
recordings (ROS bags in CABLE_IDENT_BAGS) whose self-driven moves are added to
the fit; the simulator's arm needs none."""
import collections.abc
import json
import os

import numpy as np

from . import config

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
ARMS_DIR = os.environ.get('WAM_SIM_ARMS', os.path.join(REPO, 'arms'))
BAGS = os.environ.get('CABLE_IDENT_BAGS', os.path.join(REPO, 'teleop_logs'))


def _arm(name):
    d = os.path.join(ARMS_DIR, name)
    spec = json.load(open(os.path.join(d, 'arm.json')))
    logs = [os.path.join(d, p) for p in spec.get('excitation', [])]
    cfg = os.path.join(d, spec['config'])
    group = config.read(cfg)[spec.get('group', 'wam7w')]
    return dict(robot=name, dir=d,
                config=cfg, group=spec.get('group', 'wam7w'), dof=len(group['kinematics']['moving']),
                TM=np.array(group['low_level']['j2mp'], float)[:4, :4],     # motor angle = TM q, J1-J4
                topic=spec.get('topic', '/follower/joint_states'),
                excitation=[p for p in logs if os.path.exists(p)],          # the listed logs that are here
                missing=[p for p in logs if not os.path.exists(p)],
                bags=spec.get('bags', []),
                cogging=os.path.join(d, spec['cogging']) if spec.get('cogging') else None,
                header='fit.h', namespace='cable_params_%s' % name.replace('-', '_'))


class _Arms(collections.abc.Mapping):
    """{name: arm}, each folder read when it is asked for: a broken one does not stop the others."""

    def __iter__(self):
        return (n for n in sorted(os.listdir(ARMS_DIR)) if os.path.exists(os.path.join(ARMS_DIR, n, 'arm.json')))

    def __len__(self):
        return len(list(iter(self)))

    def __contains__(self, name):
        return name in list(iter(self))

    def __getitem__(self, name):
        if name not in self:
            raise KeyError(name)
        return _arm(name)


ARMS = _Arms()
