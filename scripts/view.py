"""Open an arm's model, with the CAD meshes, in MuJoCo's viewer (physics only, no controller).
    python scripts/view.py [ARM]          (on macOS the viewer needs mjpython: mjpython scripts/view.py)"""
import argparse
import os
import sys

import mujoco
import mujoco.viewer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from wam_sim import mjcf   # noqa: E402

from look import style     # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('arm', nargs='?', default='slax')
parser.add_argument('--style', choices=['plain', *style.STYLES], default=style.DEFAULT_STYLE)
args = parser.parse_args()
xml = mjcf.build(args.arm, meshes=True)
if args.style != 'plain':
    xml = style.restyle(xml, args.style)
m = mujoco.MjModel.from_xml_string(xml)
if args.style == 'slate':
    m.vis.global_.fovy = 40  # Leave room for the upright arm when resetting the viewer.
d = mujoco.MjData(m)
d.qpos[:7] = [0.0, -1.5, 0.0, 2.0, 0.0, 0.5, 0.0]
mujoco.mj_forward(m, d)
mujoco.viewer.launch(m, d)
