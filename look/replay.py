"""Replay seven measured encoder channels at real speed in the paper renderer."""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from look import palettes, render, style
from wam_sim import mjcf


def recorded(path, start, duration, fps):
    raw = np.loadtxt(path, delimiter=',', skiprows=2, usecols=range(8))
    t, q = raw[:, 0], raw[:, 1:]
    frames = start + np.arange(round(duration*fps))/fps
    if not np.isfinite(raw).all() or not np.all(np.diff(t) > 0):
        raise ValueError('A time-ordered log with finite readings is required')
    if frames[0] < t[0] or frames[-1] > t[-1]:
        raise ValueError('The requested clip must lie inside the recording')
    return np.array([np.interp(frames, t, joint) for joint in q.T]).T


def fixed_camera(t):
    return 57, .345, .24, 1.12, 1.46


def movie(log, start=332.5, duration=18, fps=30, palette=style.DEFAULT_STYLE,
          camera=fixed_camera, width=1440, preview=False):
    q = recorded(log, start, duration, fps)
    model = mujoco.MjModel.from_xml_string(style.restyle(mjcf.build(meshes=True), palette))
    if np.any(q < model.jnt_range[:, 0]) or np.any(q > model.jnt_range[:, 1]):
        raise ValueError('Check the log and model joint conventions')
    out = palettes.HERE / 'out'
    out.mkdir(exist_ok=True)
    suffix = 'replay' if camera is fixed_camera else f'{fps}fps'
    file = out / f'WAM-{palette}-{suffix}.mp4'
    w, h = (512, 288) if preview else (width, 1080)
    data = mujoco.MjData(model)
    with render.Renderer(model, w, h, renderer='paper', ss=2) as renderer:
        def frame(i):
            data.qpos[:] = q[i]
            mujoco.mj_forward(model, data)
            return renderer.render(data, camera(i/fps))

        if preview:
            samples = [frame(i) for i in np.linspace(0,len(q)-1,12,dtype=int)]
            imageio.imwrite(out/'iris-framing.png',
                            np.vstack([np.hstack(samples[i:i+3]) for i in range(0,12,3)]))
            return
        pending = file.with_suffix('.partial.mp4')
        with imageio.get_writer(str(pending), fps=fps, codec='libx264', quality=None, pixelformat='yuv420p',
                                macro_block_size=8, ffmpeg_params=['-preset','medium','-crf','15',
                                '-movflags','+faststart','-threads','4']) as writer:
            for i in range(len(q)):
                writer.append_data(frame(i))
                if (i+1)%30 == 0:
                    print(f'{i+1}/{len(q)} frames',flush=True)
        pending.replace(file)
    print(file)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('--start', type=float, default=332.5)
    p.add_argument('--duration', type=float, default=18)
    p.add_argument('--palette', choices=style.PALETTES, default=style.DEFAULT_STYLE)
    args = p.parse_args()
    movie(args.log, args.start, args.duration, palette=args.palette)
