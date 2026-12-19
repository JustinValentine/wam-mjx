"""Default to the paper renderer for WAM illustrations. Task objects and
other scenes use Filament. Explicit 'classic' and 'filament' overrides are supported.

    from look import render, style
    m = mujoco.MjModel.from_xml_string(style.restyle(mjcf.build(meshes=True)))
    d = mujoco.MjData(m); d.qpos[:7] = q; mujoco.mj_forward(m, d)
    with render.Renderer(m, 1920, 1080) as r:
        render.save(r.render(d, render.cam()), 'out.png')
"""
import numpy as np
import mujoco


def cam(lookat=(0.0, 0.0, 1.05), distance=3.0, azimuth=135.0, elevation=-8.0):
    """A free camera (MuJoCo convention: azimuth in degrees about z, elevation negative = above)."""
    c = mujoco.MjvCamera()
    c.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


class Renderer:
    """One renderer for many frames. ss: supersampling factor (render ss x larger, average down)."""

    def __init__(self, model, width=1920, height=1080, renderer='auto', ss=1, msaa=4, white=None):
        if renderer in ('auto', 'paper'):
            from look import paper
            if renderer == 'auto':
                renderer = 'paper' if paper.palette_for(model) else 'filament'
        self.m, self.w, self.h, self.ss, self.kind = model, width, height, ss, renderer
        self.haze = False
        W, H = width * ss, height * ss
        if renderer == 'paper':
            self._r = paper.Renderer(model, width, height, ss=max(2, ss), white=white)
        elif renderer == 'filament':
            from mujoco import mjrf
            from mujoco.rendering.filament import model_scene, renderer as fr
            self._fr = fr
            self._ctx = mjrf.Context(mjrf.ContextConfig())
            self._r = fr.Renderer(self._ctx)
            scene = self._r.scene('scn')
            self._ms = model_scene.ModelScene(self._ctx, model, scene)
            self._opt = mujoco.MjvOption()                  # geom groups 0-2 shown, as in the viewer
            self._ms._renderables.set_options(self._opt)
            if msaa:
                scene.set_msaa(msaa)
            clear = _numeric(model, 'filament.clear_color')
            if clear is not None:
                self._ctx.set_clear_color(list(clear[:3]))
            self._px = np.empty((H, W, 3), np.uint8)
            self._r.target('out', self._px)
        else:
            if W > model.vis.global_.offwidth or H > model.vis.global_.offheight:
                model.vis.global_.offwidth, model.vis.global_.offheight = max(W, model.vis.global_.offwidth), max(H, model.vis.global_.offheight)
            self._r = mujoco.Renderer(model, H, W)
            self._opt = mujoco.MjvOption()
            self._r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = model.vis.map.fogend > model.vis.map.fogstart + 1e-9 and _numeric(model, 'filament.fog.enabled') is not None

    def render(self, data, camera):
        """RGB uint8 (height, width, 3) of data seen from camera (MjvCamera, or a dict for cam())."""
        if isinstance(camera, dict):
            camera = cam(**camera)
        if self.kind == 'paper':
            return self._r.render(data, camera)
        if self.kind == 'filament':
            self._ms.update(data)
            view = self._fr.View(scene='scn', target='out', camera=mujoco.mjv_camera2GLCamera(self.m, data, camera), haze=self.haze)
            self._r.render([view])
            img = self._px
        else:
            self._r.update_scene(data, camera, self._opt)
            img = self._r.render()
        if self.ss > 1:
            s = self.ss
            img = img.reshape(self.h, s, self.w, s, 3).mean((1, 3)).round().astype(np.uint8)
        else:
            img = img.copy()
        return img

    def close(self):
        if self.kind == 'filament':
            del self._ms, self._r, self._ctx
        else:
            self._r.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _numeric(m, name):
    for i in range(m.nnumeric):
        if m.numeric(i).name == name:
            a, n = m.numeric_adr[i], m.numeric_size[i]
            return m.numeric_data[a:a + n]
    return None


def vignette(img, strength=0.25):
    """Darken the corners (for the classic renderer; Filament has its own)."""
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    r = np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)) / np.sqrt(2)
    f = 1 - strength * np.clip((r - 0.35) / 0.65, 0, 1) ** 2
    return (img * f[..., None]).round().astype(np.uint8)


def save(img, path):
    from PIL import Image
    Image.fromarray(img).save(path)


def clip(model, qpos, path, camera, fps=30, width=1280, height=720, renderer='auto', ss=1, data=None):
    """Render a joint trajectory to MP4 (or GIF by extension). qpos: (T, nq) or (T, k) for the
    first k joints; camera: one camera, or a function of the frame index (0..T-1) giving one."""
    d = data if data is not None else mujoco.MjData(model)
    frames = []
    with Renderer(model, width, height, renderer, ss) as r:
        for i, q in enumerate(qpos):
            d.qpos[:len(q)] = q
            mujoco.mj_forward(model, d)
            c = camera(i) if callable(camera) else camera
            frames.append(r.render(d, c))
    write(frames, path, fps)
    return frames


def write(frames, path, fps=30):
    if path.endswith('.gif'):
        from PIL import Image
        ims = [Image.fromarray(f) for f in frames]
        ims[0].save(path, save_all=True, append_images=ims[1:], duration=round(1000 / fps), loop=0, optimize=True)
    else:
        import imageio.v2 as imageio
        with imageio.get_writer(path, fps=fps, codec='libx264', quality=None, pixelformat='yuv420p',
                                macro_block_size=8, ffmpeg_params=['-preset', 'slow', '-crf', '16']) as w:
            for f in frames:
                w.append_data(f)
