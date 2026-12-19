"""Video of the swing-up and balance on the wrist force sensor alone (no camera), gripper off.

    python examples/balance/scripts/render_swing_force.py [NAME] [--style iris] [--size 1920 1080] [--band-limited]

writes examples/balance/out/NAME.mp4 (default swingup_force). One random elastic arm; a sideways
push at the top at 16 s. --band-limited: balance.band_limited(), the balance law rolled off above 2 Hz.
"""
import argparse
import os
import sys

os.environ['WAM_POLE_MOUNT'] = 'bare'                       # read when model.py is imported

import imageio.v2 as imageio
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', '..')))

import jax  # noqa: E402
import mujoco  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from balance import Runner, band_limited, force_swingup, pole_kw  # noqa: E402
from look import render, style  # noqa: E402
import model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('name', nargs='?', default='swingup_force')
ap.add_argument('--style', default=style.DEFAULT_STYLE, choices=style.STYLES)
ap.add_argument('--size', type=int, nargs=2, default=(1280, 720))
ap.add_argument('--preview', action='store_true')
ap.add_argument('--band-limited', action='store_true')
a = ap.parse_args()
SEC, FPS, SIZE, PUSH = 24.0, 30, tuple(a.size), (16.0, 0.04)
cfg = (band_limited if a.band_limited else force_swingup)(hang0=0.05)      # the pole swinging 3 deg at the start
r = Runner(cfg, keys=jax.random.split(jax.random.PRNGKey(2), 1), elastic=True, seed=2)       # one random elastic arm
P = np.zeros((1, 1, 5))
P[0, 0] = (PUSH[0], 0.02, 0.0, PUSH[1] / 0.02, 0.0)                                           # a sideways push at the top
res, lg = r.run(SEC, pushes=P, seed=2, chunk_s=SEC, decimate=1, keep=('q', 'pq', 'mode', 'mag', 'est', 'tilt'))
t, q, pq, md = np.asarray(lg['t']), np.asarray(lg['q'][0]), np.asarray(lg['pq'][0]), np.asarray(lg['mode'][0])
mag = np.degrees(np.asarray(lg['mag'][0]))
print('caught at %s s; tilt from upright in the last 3 s: at most %.1f deg' % (np.round(t[1:][np.diff(md) == 1], 1), mag[t > SEC - 3].max()))

m = mujoco.MjModel.from_xml_string(style.restyle(model.build(meshes=True, free_axis=True, **pole_kw(cfg)), a.style,
                                                 width=SIZE[0], height=SIZE[1]))
d = mujoco.MjData(m)
gx, gy = m.joint('gx').qposadr[0], m.joint('gy').qposadr[0]
cam = render.cam(lookat=(0.30, 0.0, 1.26), distance=3.08, azimuth=130.0, elevation=-12.0)
out = os.path.join(HERE, '..', 'out')
os.makedirs(out, exist_ok=True)
base = os.path.join(out, a.name)
K = SIZE[1] / 1080


def font(size):
    try:
        return ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', round(size*K))
    except OSError:
        return ImageFont.load_default(size=round(size*K))


title, body = font(40), font(30)
BAL = 'Balance (LQR, band-limited)' if a.band_limited else 'Balance (LQR)'


def frame(tf):
    i = int(np.searchsorted(t, tf))
    d.qpos[:7] = q[i]
    d.qpos[gx], d.qpos[gy] = pq[i]
    mujoco.mj_forward(m, d)
    img = Image.fromarray(R.render(d, cam))
    dr = ImageDraw.Draw(img)
    what = 'Pole hanging, sensor zeroed' if tf < cfg.hold_s else (BAL if md[i] == 1 else 'Swing-up')
    dr.text((K*58, K*48), f'{tf:4.1f} s    {what}', fill=(48, 48, 89), font=title)
    dr.text((K*58, K*108), 'Wrist force sensor and accelerometer only', fill=(89, 88, 117), font=body)
    if PUSH[0] <= tf < PUSH[0] + 0.8:
        dr.text((K*58, K*156), f'Sideways push at the tip   {PUSH[1]:.2f} N s', fill=(173, 80, 20), font=body)
    return np.asarray(img)


with render.Renderer(m, *SIZE) as R:
    print('Renderer', R.kind, flush=True)
    if a.preview:
        samples = [frame(tf) for tf in [0, 3.4, 5.4, 6.5, 10, 16.3]]
        render.save(np.vstack([np.hstack(samples[i:i+2]) for i in range(0,6,2)]), base + '_preview.png')
    else:
        pending = base + '.partial.mp4'
        with imageio.get_writer(pending, fps=FPS, codec='libx264', quality=None, pixelformat='yuv420p',
                                macro_block_size=8, ffmpeg_params=['-crf','15','-movflags','+faststart']) as writer:
            for k, tf in enumerate(np.arange(t[0], t[-1], 1.0 / FPS)):
                rgb = frame(tf)
                writer.append_data(rgb)
                if k == 10*FPS:
                    render.save(rgb, base + '_frame.png')
                if (k+1) % FPS == 0:
                    print(f'{(k+1)//FPS} / {SEC:g} seconds', flush=True)
        os.replace(pending, base + '.mp4')
        print('wrote', os.path.normpath(base + '.mp4'))
