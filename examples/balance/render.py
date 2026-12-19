"""Render the nominal arm balancing the pole through two pushes, in the restyled look.

    python render.py                     # out/balance.mp4, out/balance.gif, out/frame.png
    python render.py --rigid --style lab
    python render.py --demo                # the path routine of demo.py: out/demo.mp4
    python render.py --demo long           # the one-minute routine with the swing-ups: out/demo_long.mp4
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..')))

import mujoco  # noqa: E402

from balance import Config, Runner, pole_kw  # noqa: E402
from look import render, style  # noqa: E402
import model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=10.0)
    ap.add_argument('--pushes', type=float, nargs='*', default=[3.0, 0.04, 6.5, 0.08], help='t, N s, t, N s ...')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--size', type=int, nargs=2, default=(1280, 720))
    ap.add_argument('--style', default=style.DEFAULT_STYLE, choices=style.STYLES)
    ap.add_argument('--rigid', action='store_true')
    ap.add_argument('--ss', type=int, default=1)
    ap.add_argument('--demo', nargs='?', const='short', default=None, choices=('short', 'long'),
                    help='the path routine of demo.py (circle, eight, side moves, two pushes); long: the one-minute routine')
    a = ap.parse_args()

    labels = ()
    caption = None
    free_axis = a.demo == 'long'
    if a.demo:
        import dataclasses
        import demo
        a.seconds = demo.SECONDS
        a.pushes = [x for t, J, _ in demo.PUSHES for x in (t + Config.hold_s, J)]
        if a.demo == 'short':
            labels = (('circle', 2.0, 11.0), ('figure of eight', 11.0, 19.0), ('side moves', 19.0, 25.6))
    pts = list(zip(a.pushes[0::2], a.pushes[1::2]))
    P = np.zeros((1, max(len(pts), 1), 5))
    P[0, :, 0] = 1e9
    dirs = [np.radians(30), np.radians(90)]            # mostly outward, then sideways
    if a.demo:
        dirs = [ang for _, _, ang in demo.PUSHES]
    for i, (t, J) in enumerate(pts):
        d = dirs[i % 2]
        P[0, i] = (t, 0.02, J / 0.02 * np.cos(d), J / 0.02 * np.sin(d), 0.0)
    r = Runner(dataclasses.replace(Config(), program=demo.PROGRAM) if a.demo else Config(), elastic=not a.rigid)
    if a.demo == 'long':
        r, L, t = demo.run_long(0, not a.rigid, keep=('q', 'pq', 'mode', 'mag', 'tilt', 'failed', 'rclock'))
        q, pq = L['q'][0], L['pq'][0]
        print(demo.long_summary(L, t))
        t = t + Config.hold_s
        rc, md = L['rclock'][0], L['mode'][0]
        seen = np.maximum.accumulate(md == 1)
        # pushes on the routine clock: when each happened in real time
        pts = []
        for tp, J, _ in demo.LONG_PUSHES:
            k = np.flatnonzero(rc >= tp)
            if len(k):
                pts.append((t[k[0]], J))
        caption = lambda i: demo.long_label(rc[i], md[i], seen[i])
    else:
        res, logs = r.run(a.seconds, pushes=P, chunk_s=a.seconds, decimate=1, keep=('q', 'pq', 'tilt', 'mag', 'failed'))
        print('fell at', res['fall_time'][0], 'tilt rms %.2f deg' % np.degrees(res['tilt_rms'][0]))
        t, q, pq = logs['t'], logs['q'][0], logs['pq'][0]

    m = mujoco.MjModel.from_xml_string(style.restyle(model.build(meshes=True, free_axis=free_axis, **pole_kw(r.cfg)), a.style, width=a.size[0], height=a.size[1]))
    d = mujoco.MjData(m)
    gx, gy = m.joint('gx').qposadr[0], m.joint('gy').qposadr[0]
    cam = render.cam(lookat=(0.42, 0.0, 1.56), distance=3.4, azimuth=140.0, elevation=-5.0)
    frames = []
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 28)
    except OSError:
        font = ImageFont.load_default()
    with render.Renderer(m, a.size[0], a.size[1], ss=a.ss) as R:
        for tf in np.arange(t[0], t[-1], 1.0 / a.fps):
            i = int(np.searchsorted(t, tf))
            d.qpos[:7] = q[i]
            d.qpos[gx], d.qpos[gy] = pq[i]
            mujoco.mj_forward(m, d)
            img = Image.fromarray(R.render(d, cam))
            dr = ImageDraw.Draw(img)
            dr.text((28, 22), 't = %4.1f s' % tf, fill=(40, 40, 40), font=font)
            for name, t0, t1 in labels:
                if t0 <= tf - Config.hold_s < t1 and name:
                    dr.text((28, 94), name, fill=(40, 40, 40), font=font)
            if a.demo == 'long' and caption(i):
                dr.text((28, 94), caption(i), fill=(40, 40, 40), font=font)
            for tp, J in pts:
                if tp <= tf < tp + 0.8:
                    dr.text((28, 58), 'push %.2f N s at the top' % J, fill=(200, 60, 20), font=font)
            frames.append(np.asarray(img))
    out = os.path.join(HERE, 'out')
    os.makedirs(out, exist_ok=True)
    name = {'short': 'demo', 'long': 'demo_long'}.get(a.demo, 'balance')
    render.write(frames, os.path.join(out, name + '.mp4'), a.fps)
    small = [f[::4, ::4] for f in frames[::3]]
    render.write(small, os.path.join(out, name + '.gif'), a.fps // 3)
    render.save(frames[len(frames) // 4], os.path.join(out, name + '_frame.png' if a.demo or name == 'long' else 'frame.png'))
    print('wrote %d frames to %s/%s.mp4, %s.gif' % (len(frames), out, name, name))


if __name__ == '__main__':
    main()
