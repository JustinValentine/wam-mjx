"""Generate the WAM trajectory figure and motion clip. Run python -m look.figure."""
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from look import render, style
from wam_sim import mjcf


OUT = os.path.join(os.path.dirname(__file__), 'out')
CAMERA = dict(lookat=(.295, .18, .987), distance=2.315, azimuth=135, elevation=-19)


def motion(model, count=180):
    """Follow a tilted figure eight with the centre of the tool's distal face."""
    data = mujoco.MjData(model)
    tool = model.geom('tool')
    axis = np.array([.83, .55776, 0])
    axis /= np.linalg.norm(axis)
    cross = np.array([-axis[1], axis[0], 0])
    poses, points = [], []
    jac = np.empty((3, model.nv))
    home = np.array([.6, .65, .1, 1.95, -.3, .04, 0.])
    for t in np.arange(count) * (2*np.pi/count) + .78:
        # Seed each solve identically so repeated cycles meet at the same posture.
        data.qpos[:] = home
        goal = axis * (.64 + .265*np.cos(t)) + cross * (.13*np.sin(t))
        goal[2] = 1.005 + .123*np.sin(2*t) + .05*np.cos(t)
        for _ in range(60):
            mujoco.mj_forward(model, data)
            g = data.geom('tool')
            tip = g.xpos + tool.size[1] * g.xmat.reshape(3, 3)[:, 2]
            delta = goal - tip
            if np.linalg.norm(delta) < 1.e-6:
                break
            mujoco.mj_jac(model, data, jac, None, tip, tool.bodyid[0])
            step = jac.T @ np.linalg.solve(jac @ jac.T + .0001*np.eye(3), delta)
            data.qpos[:] += np.clip(step, -.12, .12)
            np.clip(data.qpos, *model.jnt_range.T, out=data.qpos)
        else:
            raise ValueError(f'Unreachable point {goal}')
        poses.append(data.qpos.copy())
        points.append(tip.copy())
    return np.array(poses), np.array(points)


def scene(xml, points):
    root = ET.fromstring(style.restyle(xml))
    world = root.find('worldbody')
    # The drawing surface meets the bottom of the dial for this above-table motion.
    floor = world.find("geom[@name='look_ground']")
    edge = world.find("geom[@name='look_edge']")
    level = float(edge.get('pos').split()[2]) - float(edge.get('size').split()[1])
    floor.set('pos', '0 0 %g' % level)
    vis = dict(group='1', contype='0', conaffinity='0', castshadow='false')
    colors = np.array([[.29, .16, .87], [.77, .09, .6], [1, .12, .23], [1, .39, .03]])
    for i, (start, end) in enumerate(zip(points, np.roll(points, -1, axis=0))):
        u = i / len(points)
        rgb = [np.interp(u, np.linspace(0, 1, len(colors)), col) for col in colors.T]
        rgba = style._fmt([*rgb, 1])
        ET.SubElement(world, 'geom', type='capsule', name=f'look_path{i}', rgba=rgba,
                      fromto=style._fmt12([*start, *end]), size=str(.0025+.003*u), **vis)
        if i % 15 == 0:
            ET.SubElement(world, 'geom', type='sphere', name=f'look_sample{i}', rgba=rgba,
                          pos=style._fmt12(start), size='.010', **vis)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def build():
    xml = mjcf.build(meshes=True)
    poses, points = motion(mujoco.MjModel.from_xml_string(xml))
    return scene(xml, points), poses


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    model, poses = build()
    clean = scene(mjcf.build(meshes=True), np.empty((0, 3)))
    for name, m in [(style.DEFAULT_STYLE, clean), ('trajectory', model)]:
        data = mujoco.MjData(m)
        data.qpos[:] = poses[0]
        mujoco.mj_forward(m, data)
        with render.Renderer(m, 2400, 1800, ss=2) as renderer:
            render.save(renderer.render(data, CAMERA), os.path.join(OUT, name + '.png'))
    render.clip(model, poses, os.path.join(OUT, 'trajectory.mp4'), CAMERA, fps=30, width=1280, height=960)
