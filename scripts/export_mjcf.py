"""Write an arm's MuJoCo model as plain MJCF files that load without this package:
models/<arm>/wam7.xml (rigid drive), wam7_elastic.xml (J1-J4 motors on springs) and
wam7_friction.xml (rigid drive with dry friction), meshes from models/meshes. For a 4-DOF arm
the files are wam4.xml and so on. Each has a keyframe 'home': a pose with the motors in line with the
joints and the torques that hold it, to start from (mj_resetDataKeyframe).

    python scripts/export_mjcf.py [--arm slax]

The files hold the rigid bodies, the motor rotors and the motors' viscous friction, in real units
(the actuators take libbarrett's commanded torque). The cable friction elements, the offsets, the
cogging and libbarrett's controller are not MJCF: wam_sim.sim.Sim adds them every step.

wam7_friction.xml is for use without wam_sim.sim.Sim: it carries the friction elements' sliding
level as MuJoCo's own dry friction on motors 1-4 and joints J2, J3. It has the level but not the
elements' gradual rise after a reversal, and a joint at rest holds anywhere inside its friction.
Do not load it into Sim, which would add the friction a second time."""
import xml.etree.ElementTree as ET
import argparse
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from look import style
from wam_sim import HOME, mjcf         # noqa: E402
from wam_sim.arm import ROOT, Arm      # noqa: E402


def home(m, arm):
    """The keyframe: joints at HOME, motors 1-4 of the elastic drive where the springs carry the links."""
    d = mujoco.MjData(m)
    q = np.array(HOME[:arm.dof])
    d.qpos[[m.joint('j%d' % (k + 1)).qposadr[0] for k in range(arm.dof)]] = q
    mujoco.mj_forward(m, d)
    load = d.qfrc_bias[[m.joint('j%d' % (k + 1)).dofadr[0] for k in range(arm.dof)]].copy()
    if m.nq > arm.dof:
        wind = load[:4] / [np.ravel(m.tendon_stiffness[m.tendon('e%d' % (k + 1)).id])[0] for k in range(4)]
        d.qpos[[m.joint('r%d' % (k + 1)).qposadr[0] for k in range(4)]] = arm.TM @ (q[:4] + wind)
    row = lambda x: ' '.join('%.9g' % v for v in x)
    return '<keyframe><key name="home" qpos="%s" ctrl="%s"/></keyframe>' % (row(d.qpos), row(load / m.actuator_gear[:, 0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', default='slax')
    a = ap.parse_args()
    out = os.path.join(ROOT, 'models', a.arm)
    os.makedirs(out, exist_ok=True)
    wam = 'wam%d' % Arm(a.arm).dof
    for name, elastic, dry in ((wam + '.xml', False, False), (wam + '_elastic.xml', True, False), (wam + '_friction.xml', False, True)):
        # Probe the CAD bounds with absolute paths, then make the export relocatable.
        root = ET.fromstring(style.restyle(mjcf.build(a.arm, elastic=elastic, coulomb=dry)))
        root.append(ET.fromstring(home(mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')), Arm(a.arm))))
        root.find('compiler').set('meshdir', '../meshes')
        for g in root.iter('geom'):
            g.attrib.pop('castshadow', None)                          # MuJoCo 3 does not know it
        xml = ET.tostring(root, encoding='unicode')
        path = os.path.join(out, name)
        with open(path, 'w') as f:
            if dry:
                f.write('<!-- WAM "%s", rigid drive: rigid bodies, motor rotors, viscous and dry friction, real units.\n'
                        '     Written by scripts/export_mjcf.py from arms/%s, for use without wam_sim.sim.Sim: the\n'
                        '     cable friction is here as MuJoCo\'s own dry friction (its sliding level only). -->\n'
                        % (a.arm, a.arm))
            else:
                f.write('<!-- WAM "%s", %s drive: rigid bodies, motor rotors and viscous friction, real units.\n'
                        '     Written by scripts/export_mjcf.py from arms/%s. The cable friction, offsets, cogging\n'
                        '     and the joint controller are added by wam_sim.sim.Sim, not by MuJoCo. -->\n'
                        % (a.arm, 'elastic J1-J4' if elastic else 'rigid', a.arm))
            f.write(xml + '\n')
        m = mujoco.MjModel.from_xml_path(path)                        # loads on its own
        print('wrote %s (%d bodies, %d joints)' % (os.path.relpath(path, ROOT), m.nbody, m.njnt))


if __name__ == '__main__':
    main()
