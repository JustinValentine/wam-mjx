"""Render the stills and the clip in look/out.
    python look/make_media.py [stills] [clip]      (default: both)"""
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from wam_sim import mjcf            # noqa: E402
from look import style, render      # noqa: E402

OUT = os.path.join(HERE, 'out')
POSE = [0.45, 0.65, 0.35, 1.7, -0.3, -0.7, 0.0]
HERO = dict(lookat=(.20, .125, 1.025), distance=2.45, azimuth=133, elevation=-20)


def _model(xml, qpos):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[:len(qpos)] = qpos
    mujoco.mj_forward(m, d)
    return m, d


def _label(img, text):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.text((40, 30), text, fill=(30, 30, 30) if img[40:80, 40:200].mean() > 128 else (230, 230, 230),
            font=ImageFont.load_default(size=40))
    return np.asarray(im)


def stills(W=1920, H=1080):
    base = mjcf.build(meshes=True)
    # before: the model as built, classic renderer, same camera (fovy set to the styled model's 30)
    m, d = _model(base, POSE)
    m.vis.global_.fovy = 30
    with render.Renderer(m, W, H, 'classic') as r:
        before = r.render(d, HERO)
    m, d = _model(style.restyle(base), POSE)
    with render.Renderer(m, W, H, ss=2) as r:
        after = r.render(d, HERO)
    render.save(before, os.path.join(OUT, 'before.png'))
    render.save(after, os.path.join(OUT, f'after_{style.DEFAULT_STYLE}.png'))
    half = lambda a: a.reshape(H // 2, 2, W // 2, 2, 3).mean((1, 3)).astype(np.uint8)
    render.save(np.concatenate([_label(half(before), 'before'), _label(half(after), 'after')], 1),
                os.path.join(OUT, 'before_after.png'))
    for s in style.STYLES:
        xml = style.restyle(base, s)
        with open(os.path.join(OUT, 'wam_%s.xml' % s), 'w') as f:      # for a viewer
            f.write(xml)
        m, d = _model(xml, POSE)
        with render.Renderer(m, W, H, ss=2) as r:
            render.save(r.render(d, HERO), os.path.join(OUT, 'style_%s.png' % s))
        with render.Renderer(m, W, H, 'classic') as r:          # the same style in the classic renderer
            render.save(r.render(d, HERO), os.path.join(OUT, 'classic_%s.png' % s))


def _minjerk(s):
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def clip(sty=style.DEFAULT_STYLE, T=8.0, fps=30, W=1920, H=1080, ss=2):
    """The arm moves through a few poses (minimum-jerk between holds) while the camera orbits slowly."""
    keys = [POSE,
            [-0.35, 0.85, -0.25, 1.3, 0.5, 0.45, 0.9],
            [0.15, -0.25, 0.4, 2.1, 0.0, -1.0, -0.6],
            [0.9, 0.5, -0.3, 1.5, -0.6, -0.4, 0.3],
            POSE]
    n = int(T * fps)
    seg = (n - 1) / (len(keys) - 1)
    hold = 0.18                                  # fraction of each segment spent still
    Q = []
    for i in range(n):
        k = min(int(i / seg), len(keys) - 2)
        s = np.clip((i / seg - k - hold / 2) / (1 - hold), 0, 1)
        Q.append(np.array(keys[k]) + _minjerk(s) * (np.array(keys[k + 1]) - np.array(keys[k])))
    m, d = _model(style.restyle(mjcf.build(meshes=True), sty), POSE)

    def cam(i):
        u = _minjerk(i / (n - 1))
        if sty in style.PLATE_STYLES:
            return dict(lookat=(.18, .05, 1.08), distance=2.86,
                        azimuth=style.HERO_AZ - 20 + 40 * u, elevation=-15)
        return dict(lookat=(0.24, 0.1, 1.1 - 0.04 * u), distance=2.8 - 0.3 * u,
                    azimuth=style.HERO_AZ - 22 + 40 * u, elevation=-8 + 5 * u)
    path = os.path.join(OUT, 'clip_%s.mp4' % sty)
    frames = render.clip(m, Q, path, cam, fps=fps, width=W, height=H, ss=ss, data=d)
    render.write([f[::4, ::4] for f in frames[::2]], os.path.join(OUT, 'clip_%s_preview.gif' % sty), fps // 2)
    return path


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    todo = sys.argv[1:] or ['stills', 'clip']
    if 'stills' in todo:
        stills()
    if 'clip' in todo:
        clip()
