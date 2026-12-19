"""The README's pictures: one swing-up and balance on the wrist force sensor alone, gripper off.

    python examples/balance/scripts/render_readme.py [--size 640 740] [--fps 25]

writes media/swingup.gif and media/swingup_strip.png (the pole hanging, three high points of the
swing, the catch, balanced). One random elastic arm, seed 2. Needs MuJoCo's Filament renderer (look/).
"""
import argparse
import os
import subprocess
import sys
import tempfile

os.environ['WAM_POLE_MOUNT'] = 'bare'                       # read when model.py is imported

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, TOP)

import imageio_ffmpeg  # noqa: E402
import jax  # noqa: E402
import mujoco  # noqa: E402
from PIL import Image, ImageChops  # noqa: E402

from balance import Runner, force_swingup, pole_kw  # noqa: E402
from look import render, style  # noqa: E402
import model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--size', type=int, nargs=2, default=(640, 740))
ap.add_argument('--fps', type=int, default=25)
ap.add_argument('--seconds', type=float, default=14.0)
a = ap.parse_args()

cfg = force_swingup(hang0=0.05)                              # the pole swinging 3 deg at the start
r = Runner(cfg, keys=jax.random.split(jax.random.PRNGKey(2), 1), elastic=True, seed=2)
res, lg = r.run(a.seconds, seed=2, chunk_s=a.seconds, decimate=1, keep=('q', 'pq', 'mode', 'mag'))
t, q, pq, md = np.asarray(lg['t']), np.asarray(lg['q'][0]), np.asarray(lg['pq'][0]), np.asarray(lg['mode'][0])
mag = np.degrees(np.asarray(lg['mag'][0]))
caught = float(t[1:][np.diff(md) == 1][0])
print('caught at %.2f s; tilt from upright in the last 3 s: at most %.1f deg' % (caught, mag[t > a.seconds - 3].max()))

# the strip: hanging, the last three high points before the catch, the catch, balanced
k = np.flatnonzero((t[1:-1] > cfg.hold_s) & (t[1:-1] < caught - 0.3) & (mag[1:-1] < mag[:-2]) & (mag[1:-1] <= mag[2:])) + 1
k = k[mag[k] < 170]
tops = [float(t[j]) for j in k[-3:]]
times = [cfg.hold_s - 1.0] + tops + [caught, caught + 4.0]
print('strip at', np.round(times, 2), 's; high points', np.round(mag[k[-3:]], 0), 'deg from upright')

out = os.path.join(TOP, 'media')
os.makedirs(out, exist_ok=True)
cam = render.cam(lookat=(0.30, 0.0, 1.22), distance=2.9, azimuth=130.0, elevation=-12.0)


def scene(W, H):
    m = mujoco.MjModel.from_xml_string(style.restyle(model.build(meshes=True, free_axis=True, **pole_kw(cfg)), width=W, height=H))
    return m, mujoco.MjData(m)


def pose(m, d, tf):
    i = int(np.searchsorted(t, tf))
    d.qpos[:] = 0
    d.qpos[:7] = q[i]
    d.qpos[m.joint('gx').qposadr[0]], d.qpos[m.joint('gy').qposadr[0]] = pq[i]
    mujoco.mj_forward(m, d)


m, d = scene(1300, 1500)
with render.Renderer(m, 1300, 1500, ss=3, white=True) as R:
    ims = []
    for tf in times:
        pose(m, d, tf)
        ims.append(Image.fromarray(R.render(d, cam)).convert('RGB'))
bb = [ImageChops.difference(im, Image.new('RGB', im.size, 'white')).getbbox() for im in ims]
x0, y0 = min(b[0] for b in bb) - 10, min(b[1] for b in bb) - 10
x1, y1 = max(b[2] for b in bb) + 10, max(b[3] for b in bb) + 10
strip = Image.new('RGB', (len(ims) * (x1 - x0), y1 - y0), 'white')            # one box for all six (same camera)
for i, im in enumerate(ims):
    strip.paste(im.crop((x0, y0, x1, y1)), (i * (x1 - x0), 0))
strip = strip.resize((2400, round(2400 * strip.height / strip.width)), Image.LANCZOS)
strip.save(os.path.join(out, 'swingup_strip.png'), optimize=True)
print('wrote media/swingup_strip.png', strip.size)

# the gif: from just before the release to a few seconds of balance, faded at the loop's seam
W, H = a.size
T0, T1, FADE = cfg.hold_s - 0.6, caught + 3.6, 0.4
m, d = scene(W, H)
with tempfile.TemporaryDirectory() as tmp, render.Renderer(m, W, H, ss=3, white=True) as R:
    tt = np.arange(T0, T1, 1.0 / a.fps)
    for n, tf in enumerate(tt):
        pose(m, d, tf)
        rgb = R.render(d, cam)[..., :3].astype(float)
        w = min(1.0, (tf - T0) / FADE, (T1 - tf) / FADE)
        Image.fromarray(np.round(255 - w * (255 - rgb)).astype(np.uint8)).save('%s/%04d.png' % (tmp, n))
    gif = os.path.join(out, 'swingup.gif')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i', tmp + '/%04d.png',
                    '-filter_complex', '[0:v]split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle',
                    '-loop', '0', gif], check=True)
print('wrote media/swingup.gif, %d frames, %.1f MB' % (len(tt), os.path.getsize(gif) / 1e6))
