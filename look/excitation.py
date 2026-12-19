"""Video of the built-in excitation run.

    python -m look.excitation [NAME] [--gripper] [--size 1920 1080] [--fps 60] [--no-caption] [--preview]

writes look/out/NAME.mp4 (default excitation) and NAME_frame.png. The arm follows the reference
of the built-in run of robot/wam_excitation: 60 s, J1-J4 on a five-harmonic Fourier path with a
20 s period, the wrist held at zero. It is the reference, drawn by forward kinematics, not a
recording or a simulation of the arm following it. --gripper: a Robotiq 2F-140 on the tool
(look/gripper.py) in place of the plain tool. --preview: every 20th frame.
"""
import argparse
import os
import sys

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'experiments'))

from common import builtin_excitation  # noqa: E402
from look import gripper, paper, render, style  # noqa: E402
from wam_sim import mjcf  # noqa: E402

SEC = 60.0
AZIMUTH, ELEVATION = 130.0, -12.0


def camera(model, data, q, width, height, margin=0.06):
    """A fixed camera that keeps the arm in the picture over the whole run: the screen box of
    everything drawn, over the poses q, centred, with a margin."""
    cam = render.cam(lookat=(0, 0, 0), distance=1.0, azimuth=AZIMUTH, elevation=ELEVATION)
    az, slope, _, _, _ = paper.camera_parameters(cam, model.vis.global_.fovy)
    a, e = np.radians(az), np.arctan(slope)
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.array([-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)])
    axes = np.stack([right, up], 1)
    shapes = []                                            # (geom, points in its own frame)
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.name in ('floor', 'look_ground'):
            continue
        if g.type[0] == mujoco.mjtGeom.mjGEOM_MESH:
            k = g.dataid[0]
            pts = model.mesh_vert[model.mesh_vertadr[k]:model.mesh_vertadr[k] + model.mesh_vertnum[k]][::7]
        else:                                              # a cylinder or box: the corners of its bounding box
            half = np.array([g.size[0], g.size[0], g.size[1]]) if g.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER else g.size
            pts = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
        shapes.append((i, pts))
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for row in q[::max(1, len(q) // 300)]:
        data.qpos[:4] = row
        mujoco.mj_forward(model, data)
        for i, pts in shapes:
            p = (pts @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]) @ axes
            lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
    centre, size = (lo + hi) / 2, (hi - lo) * (1 + 2 * margin)
    span = max(size[1], size[0] * height / width)                  # the picture's height in metres
    cam.lookat[:] = centre[0] * right + centre[1] * up
    cam.distance = span / (2 * np.tan(np.radians(model.vis.global_.fovy) / 2))
    return cam


def font(size):
    try:
        return ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', size)
    except OSError:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name', nargs='?', default='excitation')
    ap.add_argument('--size', type=int, nargs=2, default=(1920, 1080))
    ap.add_argument('--fps', type=int, default=60)
    ap.add_argument('--ss', type=int, default=2, help='supersampling')
    ap.add_argument('--no-caption', action='store_true')
    ap.add_argument('--gripper', action='store_true')
    ap.add_argument('--preview', action='store_true')
    a = ap.parse_args()
    W, H = a.size
    tool = gripper.robotiq_2f140() if a.gripper else {}
    model = mujoco.MjModel.from_xml_string(style.restyle(mjcf.build(meshes=True, **tool), width=W, height=H))
    data = mujoco.MjData(model)
    t = np.arange(0.0, SEC + 0.5 / a.fps, 1.0 / a.fps)
    q, _ = builtin_excitation(t)
    cam = camera(model, data, q, W, H)
    out = os.path.join(HERE, 'out')
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, a.name)
    big, small = font(round(42 * H / 1080)), font(round(30 * H / 1080))
    step = 20 if a.preview else 1
    writer = imageio.get_writer(base + '.mp4', fps=a.fps / step, codec='libx264', quality=None, macro_block_size=1,
                                output_params=['-crf', '14', '-preset', 'slow'])
    with render.Renderer(model, W, H, ss=a.ss, white=True) as r:
        assert r.kind == 'paper'
        for k in range(0, len(t), step):
            data.qpos[:] = 0.0
            data.qpos[:4] = q[k]
            mujoco.mj_forward(model, data)
            img = r.render(data, cam)
            if not a.no_caption:
                im = Image.fromarray(img)
                d = ImageDraw.Draw(im)
                x, y = round(58 * H / 1080), round(44 * H / 1080)
                d.text((x, y), '%4.1f s    Excitation trajectory' % t[k], font=big, fill=(42, 40, 80))
                d.text((x, y + round(58 * H / 1080)), 'Reference for J1–J4, wrist held', font=small, fill=(86, 84, 120))
                img = np.asarray(im)
            writer.append_data(img)
            if abs(t[k] - 7.0) < 0.5 * step / a.fps:
                render.save(img, base + '_frame.png')
            if k % (10 * a.fps) == 0:
                print('%.0f s of %.0f rendered' % (t[k], SEC), flush=True)
    writer.close()
    print('wrote %s.mp4 (%d x %d, %g frames/s, %.0f s)' % (base, W, H, a.fps / step, SEC))


if __name__ == '__main__':
    main()
