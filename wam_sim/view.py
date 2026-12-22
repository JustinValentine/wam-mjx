"""Pictures and videos of the arm, for papers.

    figure('reach.png', log, sim)                    # a motion: earlier poses faded, the hand's path drawn
    strip('strip.png', log, sim, n=5)                # the same motion as a row of frames
    video('reach.mp4', log, sim)                     # or .gif
    show(log, sim)                                   # MuJoCo's viewer (on macOS run the script with mjpython)

What moves (q): a simulator log, joint angles (n, joints) or one pose, or a file of them from the real arm
(.csv, .npy, .npz). The arm: a Sim, an arm's name ('wam4'), or your own MuJoCo scene (its .xml or MjModel;
q is then joint angles or whole qpos rows). Everything visible in the scene is drawn, your objects included.

    palette   a name (PALETTES), one colour ('#0072B2', 'teal'), or parts: dict(shell='white', wrist='black')
    mount     'disc' (default), 'plate', 'pedestal', 'barrett', or False / 'none' for the bare WAM
    mount_color  colour of the support, e.g. '#677786'. The Barrett stand defaults to satin aluminium.
    view      'iso', 'front', 'back', 'left', 'right', 'top', or (azimuth, elevation) in degrees
    path      the hand's path: True, False, a colour, or the name of another site or body to follow
    lines     more paths, by colour: {'#D55E00': xyz, ...}, e.g. hand_path(q) of other runs
    points    balls, e.g. goals: xyz, or by colour {'red': xyz, ...}
    poses     how many poses a figure shows, or which rows of q: [0, 400, 999]
    width     pixels; the picture is fitted around everything in it. height: optional, pads to that size
    samples   light rays per point: 8 is clean in print, 32 takes four times as long
    background  None: transparent; or a colour (default white).  shadow: True draws one on the floor
    objects   MJCF drawn with an arm given by name: '<geom type="box" size=".3 .3 .02" pos=".6 0 1"/>'

With path=None figure and strip return the image (height, width, 4) instead, for matplotlib's imshow.
A small renderer is compiled on first use (a C++20 compiler); without one MuJoCo's own draws the pictures.
"""
import argparse
import colorsys
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time

import mujoco
import numpy as np

from . import HOME, mjcf
from .arm import Arm
from .logs import CACHE

try:
    from .look import palettes, style as looks                    # installed with pip
except ImportError:
    from look import palettes, style as looks                     # a clone

PARTS = looks.SURFACES                                            # shell joint wrist palm base tool plinth
PALETTES = dict(looks.PALETTES,
                graphite=('8E9399', 'D9DCDF', '5C6167', 'B9BDC2', '3B3F44', '2E3135', 'D3D6D9'),
                sky=('4A9BD1', 'E4EDF3', '3C5A73', 'E69F00', '27394A', '2F4558', 'C9D8E3'))
VIEWS = dict(iso=(135, -14), front=(180, -4), back=(0, -4), left=(-90, -4), right=(90, -4), top=(90, -89.9))
PATH = ('#7048B4', '#F08C32')                                     # the hand's path fades from the first to the second
BALL = '#C83C32'


def rgb(color):
    """(3,) 0-255 from '#7764CF', '7764CF', 'teal' or (r, g, b) in 0-1."""
    if not isinstance(color, str):
        return np.array(color[:3], float) * 255
    from PIL import ImageColor
    if re.fullmatch('[0-9a-fA-F]{6}', color):
        color = '#' + color
    return np.array(ImageColor.getrgb(color)[:3], float)


def palette_colors(palette):
    """The colour of every part, (7, 3), from a name, one colour, or a dict of parts."""
    if isinstance(palette, dict):
        unknown = set(palette) - set(PARTS)
        if unknown:
            raise ValueError('no part called %s; the parts are %s' % (', '.join(sorted(unknown)), ', '.join(PARTS)))
        base = palette_colors(palette.get('shell', 'iris'))
        for part, color in palette.items():
            base[PARTS.index(part)] = rgb(color)
        return base
    if isinstance(palette, str) and palette in PALETTES:
        return np.array([rgb(c) for c in PALETTES[palette]])
    try:
        c = rgb(palette)
    except (ValueError, TypeError):
        raise ValueError('palette is a colour, a dict of parts, or one of: ' + ', '.join(PALETTES)) from None
    mix = lambda a, b, w: a + (np.asarray(b, float) - a) * w
    grey = np.full(3, c.mean())
    h, l, s = colorsys.rgb_to_hls(*(c / 255))
    warm = (h < 0.2 or h > 0.9) and s > 0.15
    accent = rgb('#5DB7C4' if warm else '#F2B84B') if s > 0.08 else mix(c, [255] * 3, 0.45)
    dark = mix(mix(c, grey, 0.35), [28, 30, 44], 0.72)
    return np.array([c, mix(c, [255] * 3, 0.72), mix(mix(c, grey, 0.45), [28, 30, 44], 0.45), accent, dark,
                     mix(dark, [0] * 3, 0.1), mix(mix(c, grey, 0.4), [255] * 3, 0.66)])


def load(path):
    """(times or None, joint angles) from a file: .npy, .npz (q_true or q), or text with a header naming the
    columns t (or time) and q1, q2, ... Without a header: t and the joints, or t, q, dq, torque as our own logs."""
    if path.endswith('.npy'):
        return None, np.load(path)
    if path.endswith('.npz'):
        f = np.load(path)
        key = next((k for k in ('q_true', 'q', 'qpos') if k in f), None)
        if key is None:
            raise ValueError('%s holds %s; expected q' % (path, ', '.join(f)))
        return (f['t'] if 't' in f else None), f[key]
    names, skip, comma = [], 0, None
    with open(path) as f:
        for line in f:                                            # the lines before the numbers; the last one names the columns
            w = [x for x in re.split(r'[,;\s]+', line.strip().lstrip('#').strip()) if x]
            comma = ',' if ',' in line else ';' if ';' in line else None
            try:
                n = len([float(x) for x in w])
                if n:
                    break
            except ValueError:
                names = [x.strip('"').lower() for x in w]
            skip += 1
        else:
            raise ValueError('%s holds no numbers' % path)
    qs = [k for i in range(1, 8) for k, x in enumerate(names) if re.fullmatch(r'(q|j|joint|pos|position)[_ ]?%d' % i, x)][:7]
    if names and not qs:
        raise ValueError('%s has the columns %s; expected q1, q2, ...' % (path, ', '.join(names)))
    ts = [k for k, x in enumerate(names) if x in ('t', 'time', 'time_s', 't_s')]
    if not names:
        k = {5: 4, 8: 7, 9: 4, 15: 7, 13: 4, 22: 7, 23: 4, 32: 7}.get(n)      # t q; t q tau; t q dq tau; and a sensor's ten
        if k is None:
            raise ValueError('%s has %d columns and no header; name them in a first line: t q1 q2 ...' % (path, n))
        ts, qs = [0], list(range(1, k + 1))
    d = np.loadtxt(path, delimiter=comma, skiprows=skip, usecols=ts[:1] + qs, ndmin=2, comments=None)
    return (d[:, 0] - d[0, 0], d[:, 1:]) if ts else (None, d)


def _motion(q):
    if isinstance(q, (str, os.PathLike)):
        return load(os.fspath(q))
    if isinstance(q, dict):
        x = np.asarray(q['q_true'] if 'q_true' in q else q['q'], float)
        return q.get('t'), np.concatenate([x, np.asarray(q['objects'], float)], -1) if 'objects' in q else x
    return None, np.asarray(q, float)


def _by_color(x, default, width=3):
    if x is None:
        return []
    items = list(x.items()) if isinstance(x, dict) else [(default, x)]
    return [(rgb(c), np.asarray(v, float).reshape(-1, width)) for c, v in items]


def _renderer():
    """The compiled renderer, built once per version. None without a compiler."""
    src = os.path.join(os.path.dirname(os.path.abspath(palettes.__file__)), 'illustration.cpp')
    exe = os.path.join(CACHE, 'illustration_' + hashlib.sha1(open(src, 'rb').read()).hexdigest()[:10])
    if not os.path.exists(exe):
        os.makedirs(CACHE, exist_ok=True)
        new = '%s.%d' % (exe, os.getpid())
        try:
            subprocess.run([shutil.which('c++') or 'c++', '-O3', '-std=c++20', '-pthread', src, '-o', new], check=True,
                           capture_output=True, close_fds=False)
            os.replace(new, exe)
        except (OSError, subprocess.CalledProcessError):
            print('no C++20 compiler: using MuJoCo\'s renderer (no transparency, no faded poses)')
            return None
    return exe


# Triangles: (m, 18), three corners then three normals
def _grid(p, nrm):
    A, B, C, D = (np.concatenate([x[i, j] for x in (p, nrm)], -1) for i, j in
                  ((slice(-1), slice(-1)), (slice(1, None), slice(-1)), (slice(1, None), slice(1, None)), (slice(-1), slice(1, None))))
    t = np.concatenate([np.stack([A, B, C], 2).reshape(-1, 3, 6), np.stack([A, C, D], 2).reshape(-1, 3, 6)])
    return np.concatenate([t[..., :3].reshape(-1, 9), t[..., 3:].reshape(-1, 9)], 1)


def _ball(size, n=32, center=(0, 0, 0), part=(0, np.pi)):
    a, b = np.meshgrid(np.linspace(*part, n // 2 + 1), np.linspace(0, 2 * np.pi, n + 1), indexing='ij')
    u, size = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1), np.broadcast_to(size, 3)
    nrm = u / size
    return _grid(u * size + center, nrm / np.linalg.norm(nrm, axis=-1, keepdims=True))


def _rod(a, b, r, n=16):
    z = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    x = np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    k = np.linspace(0, 2 * np.pi, n + 1)
    c = np.cos(k)[:, None] * x + np.sin(k)[:, None] * np.cross(z, x)
    return _grid(np.stack([a + r * c, b + r * c]), np.stack([c, c]))


def _tube(xyz, r):
    keep = np.r_[True, np.linalg.norm(np.diff(xyz, axis=0), axis=1) > 1e-6]
    p = xyz[keep]
    return [np.concatenate([_rod(a, b, r), _ball(r, 12, b)]) for a, b in zip(p[:-1], p[1:])]


def _shape(m, g):
    """A geom's triangles in its own frame; None if it is not drawn."""
    T, kind, s = mujoco.mjtGeom, m.geom_type[g], m.geom_size[g]
    if kind == T.mjGEOM_MESH:
        k = m.geom_dataid[g]
        f = slice(m.mesh_faceadr[k], m.mesh_faceadr[k] + m.mesh_facenum[k])
        return np.concatenate([m.mesh_vert[m.mesh_vertadr[k] + m.mesh_face[f]].reshape(-1, 9),
                               m.mesh_normal[m.mesh_normaladr[k] + m.mesh_facenormal[f]].reshape(-1, 9)], 1)
    if kind == T.mjGEOM_SPHERE:
        return _ball(s[0], 48)
    if kind == T.mjGEOM_ELLIPSOID:
        return _ball(s, 48)
    if kind == T.mjGEOM_CAPSULE:
        up = np.array([0, 0, s[1]])
        return np.concatenate([_rod(-up, up, s[0], 48), _ball(s[0], 48, up, (0, np.pi / 2)), _ball(s[0], 48, -up, (np.pi / 2, np.pi))])
    if kind == T.mjGEOM_CYLINDER:
        v, n = palettes.cylinder(s[0], s[1])
    elif kind == T.mjGEOM_BOX:
        v, n = palettes.box(s)
    elif kind == T.mjGEOM_PLANE and s[0] > 0 and s[1] > 0:        # an endless plane is the floor: only its shadow is drawn
        v, n = palettes.box(np.array([s[0], s[1], 1e-4]))
    else:
        return None
    return np.concatenate([v.reshape(-1, 9), n.reshape(-1, 9)], 1)


class Scene:
    """What is drawn and from where. draw(q) gives the image (height, width, 4) of one pose."""

    def __init__(self, arm='slax', palette='iris', view='iso', objects='', shadow=False, background='white',
                 mount=None, mount_color=None, **build):
        arm = getattr(arm, 'sim', arm)                            # an Env
        self.colors = list(palette_colors(palette))
        style = 'factory' if isinstance(palette, str) and palette == 'factory' else looks.DEFAULT_STYLE
        if hasattr(arm, 'given'):                                 # a Sim
            if arm.given:
                arm = arm.model
            else:
                build, arm = dict(arm.build, **build), arm.arm.name
        if (mount is not None or mount_color is not None) and (
                isinstance(arm, mujoco.MjModel) or os.fspath(arm).endswith('.xml')):
            raise ValueError('mount is for a named WAM or a Sim built from one. A custom scene defines its own mount.')
        if isinstance(arm, mujoco.MjModel):
            self.m = arm
        elif os.fspath(arm).endswith('.xml'):
            self.m = mujoco.MjModel.from_xml_path(os.fspath(arm))
        else:
            build['extra_worldbody'] = build.get('extra_worldbody', '') + objects
            xml = looks.restyle(mjcf.build(arm, meshes=True, **build), style=style, mount=mount, mount_color=mount_color)
            self.m = mujoco.MjModel.from_xml_string(re.sub(r'(<geom[^>]*?) castshadow="\w+"', r'\1', xml))      # MuJoCo 3 does not know it
        self.name = arm if isinstance(arm, str) and not arm.endswith('.xml') else None
        if isinstance(view, str) and view not in VIEWS:
            raise ValueError('view is (azimuth, elevation) or one of: ' + ', '.join(VIEWS))
        self.d, self.exe, self.shadow, self.background = mujoco.MjData(self.m), _renderer(), shadow, background
        self._look(*(VIEWS[view] if isinstance(view, str) else view))
        self._joints()
        self._geoms(looks.arm_parts(style))
        self.frame = self.gl = None

    def _look(self, azimuth, elevation):
        self.azimuth, self.elevation = float(azimuth), float(np.clip(elevation, -89.9, 89.9))
        a, e = np.radians(self.azimuth - 180), np.radians(-self.elevation)
        self.eye = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        self.right = np.cross([0, 0, 1.0], self.eye)
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.eye, self.right)

    def _joints(self):
        m, last = self.m, lambda s: s.split('/')[-1]              # attached models carry a prefix: 'wam/j1'
        at = {last(m.joint(i).name): m.jnt_qposadr[i] for i in range(m.njnt)}
        self.arm_q = [at['j%d' % k] for k in range(1, 8) if 'j%d' % k in at]
        motors = {at['r%d' % k] for k in range(1, 5) if 'r%d' % k in at}
        self.rest_q = [k for k in range(m.nq) if k not in self.arm_q and k not in motors]

    def _geoms(self, parts):
        """Shapes and the colour index of each visible geom."""
        m, self.geoms, skipped = self.m, [], set()
        last = lambda s: s.split('/')[-1]
        for g in range(m.ngeom):
            name, mat = last(m.geom(g).name), m.geom_matid[g]
            surface = last(m.mat(mat).name) if mat >= 0 else ''
            mesh = last(m.mesh(m.geom_dataid[g]).name) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else ''
            color, plain = m.geom_rgba[g].copy(), np.allclose(m.geom_rgba[g], [0.5, 0.5, 0.5, 1])
            if mat >= 0 and plain:
                color = m.mat_rgba[mat].copy()
                tex = m.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB]
                if tex >= 0:                                      # a texture is drawn in its mean colour
                    n = m.tex_width[tex] * m.tex_height[tex]
                    px = m.tex_data[m.tex_adr[tex]:m.tex_adr[tex] + n * m.tex_nchannel[tex]].reshape(n, -1)
                    color[:3] *= px[:, :3].mean(0) / 255
            if color[3] < 0.05 or m.geom_group[g] > 2 or name in ('floor', 'look_ground'):
                continue                                          # hidden, collision shapes, the floor
            # A supplied model may already have been styled with a different palette.
            part = parts.get(mesh)
            if part is None and surface.startswith('look_') and surface[5:] in PARTS:
                part = surface[5:]
            part = 'shell' if name == 'forearm_end' else part
            tri = _shape(m, g)
            if tri is None:
                skipped.add(mujoco.mjtGeom(m.geom_type[g]).name[7:].lower())
                continue
            if part:
                k = PARTS.index(part)
            else:
                k = len(self.colors)
                self.colors.append(color[:3] * 255)
            m.geom_rgba[g] = [*(self.colors[k] / 255), 1]         # for MuJoCo's own renderer and viewer
            corners = np.unique(tri[:, :9].reshape(-1, 3).astype(np.float32), axis=0)
            self.geoms.append((g, tri.astype(np.float32), k, corners))
        skipped -= {'plane'}
        if skipped:
            print('not drawn: geoms of type', ', '.join(sorted(skipped)))

    def pose(self, q):
        """Set one row of q: the arm's joints, those and the objects' positions, or all of qpos."""
        q, n = np.asarray(q, float), len(self.arm_q)
        if len(q) == self.m.nq:
            self.d.qpos[:] = q
        elif n and len(q) == n:
            self.d.qpos[self.arm_q] = q
        elif n and len(q) == n + len(self.rest_q):
            self.d.qpos[self.arm_q], self.d.qpos[self.rest_q] = q[:n], q[n:]
        else:
            raise ValueError('a pose has %d numbers; this scene takes %d (the arm\'s joints)%s' % (
                len(q), n or self.m.nq, '' if self.m.nq == n or not n else ' or %d (with the objects)' % (n + len(self.rest_q))))
        mujoco.mj_kinematics(self.m, self.d)

    def place(self, q, name='flange'):
        """Where a site or body is in pose q."""
        self.pose(q)
        for kind, count, pos in ((self.m.site, self.m.nsite, self.d.site_xpos), (self.m.body, self.m.nbody, self.d.xpos)):
            for i in range(count):
                if kind(i).name.split('/')[-1] == name:
                    return pos[i].copy()
        raise ValueError('no site or body called %r in this scene' % name)

    def fit(self, poses, extra=(), width=1800, height=None, margin=0.03):
        """Frame the picture around everything in these poses."""
        lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
        axes = np.stack([self.right, self.up])
        floor = np.inf
        for q in poses:
            self.pose(q)
            for g, _, _, p in self.geoms:
                w = p @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
                u = w @ axes.T
                lo, hi, floor = np.minimum(lo, u.min(0)), np.maximum(hi, u.max(0)), min(floor, w[:, 2].min())
        for p in extra:
            u = np.atleast_2d(p) @ axes.T
            lo, hi = np.minimum(lo, u.min(0) - 0.03), np.maximum(hi, u.max(0) + 0.03)
        pad = (margin + 0.05 * self.shadow) * (hi - lo).max()
        size = hi - lo + 2 * pad
        width = int(width) // 8 * 8
        height = int(height or max(round(width * size[1] / size[0] / 8), 1) * 8)
        self.frame = (*((lo + hi) / 2), max(size[1], size[0] * height / width), width, height, float(floor))
        return self

    def _render(self, q, lines=(), points=(), moving=(), samples=8, ss=2):
        """(colour and opacity, the part of each pixel covered by what moves)."""
        cx, cy, span, w, h, floor = self.frame
        self.pose(q)
        if self.exe is None:
            return self._plain(points), None
        colors, parts = list(self.colors), []
        first = len(colors)
        colors += self.colors                                     # what moves has its own copies, from index `first`
        for g, tri, k, _ in self.geoms:
            R, x = self.d.geom_xmat[g].reshape(3, 3).T.astype(np.float32), self.d.geom_xpos[g].astype(np.float32)
            t = tri.reshape(-1, 6, 3) @ R
            t[:, :3] += x
            parts.append(np.column_stack([t.reshape(-1, 18), np.full(len(t), k + first * (g in moving))]))

        def add(tri, color):
            parts.append(np.column_stack([tri, np.full(len(tri), len(colors))]))
            colors.append(color)
        for color, xyz in lines:
            tubes = _tube(xyz, 0.006)
            for i, t in enumerate(tubes):
                f = i / max(len(tubes) - 1, 1)
                add(t, color if np.ndim(color) == 1 else color[0] + (color[1] - color[0]) * f)
        for color, xyz in points:
            for x in xyz:
                add(_ball(0.025, 32, x), color)
        mesh = np.concatenate(parts).astype(np.float32)
        linear = ((np.clip(colors, 0, 255) / 255.0) ** 2.2).astype(np.float32)
        head = np.array([w, h, ss, samples, len(mesh), len(linear), 1], np.int32)
        cam = [self.azimuth - 180, np.tan(np.radians(-self.elevation)), cx, cy, span]
        out = subprocess.run([self.exe, *('%.9g' % c for c in cam), '--shadow' if self.shadow else '--alpha', str(first)], check=True,
                             stdout=subprocess.PIPE, close_fds=False,       # no fork, which JAX warns about
                             input=head.tobytes() + np.float32(floor).tobytes() + mesh.tobytes() + linear.tobytes()).stdout
        out = np.frombuffer(out, np.uint8).reshape(h, w, 5).astype(np.float32) / 255
        return out[..., :4], out[..., 4:]

    def draw(self, q, ghosts=(), lines=(), points=(), samples=8):
        """The image of pose q, with the poses in `ghosts` faded behind it, the first the faintest."""
        moving = set()
        if len(ghosts):
            at = []
            for x in (*ghosts, q):
                self.pose(x)
                at.append(np.concatenate([self.d.geom_xpos, self.d.geom_xmat], 1))
            moving = set(np.flatnonzero(np.ptp(at, 0).max(1) > 1e-5).tolist())
        img, now = self._render(q, lines, points, moving, samples)
        if len(ghosts) and self.exe:
            acc = np.concatenate([img[..., :3] * img[..., 3:], img[..., 3:]], -1)          # colour times opacity
            final = acc.copy()
            for i, x in enumerate(ghosts):
                g, a = self._render(x, (), (), moving, max(samples // 3, 2))
                a = a * (0.2 + 0.35 * i / max(len(ghosts), 1))
                acc = acc * (1 - a) + np.concatenate([g[..., :3] * a, a], -1)
            acc = final * now + acc * (1 - now)                                            # the last pose in front
            img = np.concatenate([acc[..., :3] / np.maximum(acc[..., 3:], 1e-6), acc[..., 3:]], -1)
        if self.background is not None:
            a = img[..., 3:]
            img = np.concatenate([img[..., :3] * a + (rgb(self.background) / 255).astype(np.float32) * (1 - a), np.ones_like(a)], -1)
        return (img * 255).round().clip(0, 255).astype(np.uint8)

    def _plain(self, points):
        cx, cy, span, w, h, _ = self.frame
        g, m = self.m.vis.global_, self.m
        g.offwidth, g.offheight, g.orthographic, g.fovy = max(g.offwidth, w), max(g.offheight, h), 1, span
        mujoco.mj_forward(m, self.d)
        self.gl = self.gl or mujoco.Renderer(m, h, w)
        cam = mujoco.MjvCamera()
        cam.lookat, cam.distance, cam.azimuth, cam.elevation = self.right * cx + self.up * cy, 3.0, self.azimuth, self.elevation
        self.gl.update_scene(self.d, cam)
        for color, xyz in points:
            for x in xyz:
                mujoco.mjv_initGeom(self.gl.scene.geoms[self.gl.scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.025] * 3, x,
                                    np.eye(3).ravel(), np.array([*color, 255], np.float32) / 255)
                self.gl.scene.ngeom += 1
        return np.concatenate([self.gl.render() / 255.0, np.ones((h, w, 1))], -1).astype(np.float32)

    def trace(self, q, path):
        """The hand's path as a coloured line: [(colour, xyz)] or []."""
        if path is False or path is None or len(q) < 2:
            return []
        color, name = (rgb(PATH[0]), rgb(PATH[1])), 'flange'
        if isinstance(path, str):
            try:
                color = rgb(path)
            except ValueError:
                name = path
        elif not self._has('flange'):
            return []                                             # someone's scene, with no flange to follow
        rows = np.linspace(0, len(q) - 1, min(len(q), 5000)).round().astype(int)
        xyz = np.array([self.place(q[i], name) for i in rows])
        way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
        at = np.linspace(0, way[-1], int(np.clip(way[-1] / 0.01, 2, 1500)))                      # a point every cm
        xyz = np.stack([np.interp(at, way, x) for x in xyz.T], 1)
        return [(color, xyz)] if np.ptp(xyz, 0).max() > 0.01 else []

    def _has(self, name):
        m = self.m
        return any(kind(i).name.split('/')[-1] == name for kind, n in ((m.site, m.nsite), (m.body, m.nbody)) for i in range(n))


def _setup(q, arm, path, lines, points, scene):
    t, q = _motion(q)
    q, s = np.atleast_2d(q), Scene(arm, **scene)
    if q.ndim > 2:
        raise ValueError('q has the shape %s; draw one arm at a time, e.g. q[0]' % (q.shape,))
    if q.shape[1] == 4 and len(s.arm_q) == 7:
        print('the log has joints 1-4; the wrist is drawn at zero')
        q = np.hstack([q, np.zeros((len(q), 3))])
    return t, q, s, s.trace(q, path) + _by_color(lines, PATH[0]), _by_color(points, BALL)


def _save(path, img):
    from PIL import Image
    if path is None:
        return img
    x = Image.fromarray(img)
    (x if path.endswith('.png') and (img[..., 3] < 255).any() else x.convert('RGB')).save(path, dpi=(300, 300))
    print('wrote', path)


def _pick(s, q, poses):
    """Which rows of q to show: given, or evenly spaced along the way the hand (or any object) moves."""
    if not np.isscalar(poses):
        return [int(i) % len(q) for i in poses]
    if len(q) == 1 or poses < 2:
        return [len(q) - 1]
    rows = np.linspace(0, len(q) - 1, min(len(q), 200)).round().astype(int)
    p = []
    for i in rows:
        s.pose(q[i])
        p.append(s.d.geom_xpos.copy())
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=2).max(1))]
    if way[-1] < 0.02:
        return [len(q) - 1]
    return np.interp(np.linspace(0, way[-1], poses), way, rows).round().astype(int).tolist()


def figure(file, q, arm='slax', poses=4, path=True, lines=None, points=None, width=1800, height=None, samples=8, **scene):
    """A still: the last pose in full, earlier ones faded, and the path of the hand."""
    _, q, s, lines, points = _setup(q, arm, path, lines, points, scene)
    show = q[_pick(s, q, poses)]
    s.fit(show, [x for _, x in lines + points], width, height)
    return _save(file, s.draw(show[-1], show[:-1], lines, points, samples))


def strip(file, q, arm='slax', n=5, poses=None, path=False, lines=None, points=None, width=2400, gap=0.0, samples=8,
          **scene):
    """A row of n frames, from the same camera."""
    _, q, s, lines, points = _setup(q, arm, path, lines, points, scene)
    show = q[_pick(s, q, poses if poses is not None else n)]
    one = int((width - gap * width * (len(show) - 1)) / len(show))
    s.fit(show, [x for _, x in lines + points], one)
    frames = [s.draw(x, (), lines, points, samples) for x in show]
    blank = np.zeros((frames[0].shape[0], int(gap * width), 4), np.uint8)
    if s.background is not None:
        blank[:] = [*rgb(s.background), 255]
    row = [x for f in frames for x in (f, blank)][:-1]
    return _save(file, np.concatenate(row, 1))


def video(file, q, arm='slax', hz=500, t=None, speed=1.0, fps=30, path=False, lines=None, points=None, width=640, height=None,
          samples=4, **scene):
    """A motion at hz rows a second, or with the time of each row in t (read from a file that has it).
    speed 0.5 plays at half speed. points with a row for every row of q are one ball that moves, also by colour."""
    clock, q, s, lines, balls = _setup(q, arm, path, lines, points, scene)
    if s.background is None:
        raise ValueError('a video has no transparency: give background a colour')
    t = np.asarray(t if t is not None else clock if clock is not None else np.arange(len(q)) / hz, float)
    fps = min(fps, 20) if file.endswith('.gif') else fps
    rows = np.searchsorted(t, np.arange(t[0], t[-1], speed / fps)).clip(0, len(q) - 1)
    s.fit(q[np.linspace(0, len(q) - 1, min(len(q), 60)).round().astype(int)], [x for _, x in lines + balls], width, height)
    frames = []
    for k, i in enumerate(rows):
        if sys.stdout.isatty():
            print('\rframe %d of %d' % (k + 1, len(rows)), end='\n' if k + 1 == len(rows) else '', flush=True)
        now = [(c, x[i:i + 1] if len(x) == len(q) else x) for c, x in balls]
        frames.append(s.draw(q[i], (), lines, now, samples)[..., :3])
    if file.endswith('.gif'):
        _gif(file, frames, [c for c, _ in lines + balls], fps)
    else:
        try:
            import imageio.v2 as imageio
        except ImportError:
            raise ImportError('a video file needs: pip install "wam-mjx[video]" (.gif works without)') from None
        with imageio.get_writer(file, fps=fps, codec='libx264', quality=None, pixelformat='yuv420p', macro_block_size=8,
                                ffmpeg_params=['-crf', '16']) as w:
            for x in frames:
                w.append_data(x)
    print('wrote', file)


def _gif(file, frames, colors, fps):
    """One set of 256 colours for the whole clip, so that nothing flickers. It always holds the background and shades
    of the colours of the goals and paths: they cover few pixels, and would otherwise turn grey."""
    from PIL import Image
    some = np.concatenate(frames[::len(frames) // 12 + 1])[::2, ::2]
    keep = [frames[0][0, 0]] + [np.clip(c * k, 0, 255) for c in colors[:8] for k in np.linspace(0.45, 1.15, 8)]
    table = np.array(Image.fromarray(some).quantize(256 - len(keep)).getpalette()).reshape(-1, 3)[:256 - len(keep)]
    table[np.linalg.norm(table - keep[0], axis=1) < 12] = keep[0]        # or the background would take a near neighbour
    palette = Image.new('P', (1, 1))
    palette.putpalette(np.concatenate([table, np.array(keep)]).round().astype(np.uint8).ravel().tolist())
    f = [Image.fromarray(x).quantize(palette=palette, dither=Image.Dither.NONE) for x in frames]
    f[0].save(file, save_all=True, append_images=f[1:], duration=1000 / fps, loop=0)


def hand_path(q, arm='slax', at='flange', **scene):
    """(n, 3) positions of the hand (or another site or body) along a motion, for lines."""
    _, q = _motion(q)
    s = Scene(arm, **scene)
    return np.array([s.place(x, at) for x in np.atleast_2d(q)])


def swatches(file, arm='slax', width=1800):
    """One picture with every palette, to choose from."""
    from PIL import Image, ImageDraw, ImageFont
    q = HOME[:Arm(arm).dof] if isinstance(arm, str) and not arm.endswith('.xml') else HOME
    w = width // len(PALETTES)
    row = np.concatenate([figure(None, q, arm, palette=p, width=w) for p in PALETTES], 1)
    img = Image.new('RGB', (row.shape[1], row.shape[0] + w // 6), 'white')
    img.paste(Image.fromarray(row).convert('RGB'))
    for i, name in enumerate(PALETTES):
        ImageDraw.Draw(img).text(((i + 0.5) * row.shape[1] / len(PALETTES), row.shape[0] + w // 12), name, fill='#202936',
                                 font=ImageFont.load_default(size=w // 12), anchor='mm')
    img.save(file)
    print('wrote', file)


def show(q, arm='slax', hz=500, **scene):
    """Play a motion in MuJoCo's viewer, in a loop."""
    import mujoco.viewer
    _, q = _motion(q)
    s = Scene(arm, **scene)
    with mujoco.viewer.launch_passive(s.m, s.d) as v:
        while v.is_running():
            for x in np.atleast_2d(q)[::max(hz // 50, 1)]:
                s.pose(x)
                mujoco.mj_forward(s.m, s.d)
                v.sync()
                time.sleep(0.02)
                if not v.is_running():
                    break


def main(argv=None, prog='python -m wam_sim.view'):
    ap = argparse.ArgumentParser(prog=prog, description='A picture or video from a log of joint angles.')
    ap.add_argument('log', help='.csv or other text with columns t, q1, q2, ...; .npy; .npz')
    ap.add_argument('out', help='.png or .jpg for a figure, .mp4 or .gif for a video')
    ap.add_argument('--arm', default='slax', help='arm name, or a MuJoCo scene (.xml)')
    ap.add_argument('--palette', default='iris', help='%s, or a colour such as "#0072B2"' % ', '.join(PALETTES))
    ap.add_argument('--mount', choices=looks.MOUNTS, help='support under the WAM (default disc)')
    ap.add_argument('--mount-color', help='colour of the support, e.g. "#677786"')
    ap.add_argument('--view', default='iso', help='%s, or azimuth,elevation' % ', '.join(VIEWS))
    ap.add_argument('--poses', type=int, default=4, help='poses in a figure')
    ap.add_argument('--strip', type=int, metavar='N', help='a row of N frames instead of one picture')
    ap.add_argument('--from', type=float, dest='start', help='start at this time in the log, s')
    ap.add_argument('--to', type=float, dest='end', help='end at this time in the log, s')
    ap.add_argument('--hz', type=float, default=500, help='rows a second, for a log without times')
    ap.add_argument('--speed', type=float, default=1.0, help='of a video')
    ap.add_argument('--width', type=int, help='pixels')
    ap.add_argument('--transparent', action='store_true', help='no background')
    ap.add_argument('--shadow', action='store_true', help='a shadow on the floor')
    a = ap.parse_args(argv)
    t, q = load(a.log)
    t = np.arange(len(q)) / a.hz if t is None else t
    keep = (t >= (a.start or 0)) & (t <= (a.end if a.end is not None else np.inf))
    if not keep.any():
        ap.error('the log runs from 0 to %.1f s' % t[-1])
    view = a.view if a.view in VIEWS else tuple(float(x) for x in a.view.split(','))
    kw = dict(arm=a.arm, palette=a.palette, mount=a.mount, mount_color=a.mount_color, view=view,
              shadow=a.shadow, **({'width': a.width} if a.width else {}))
    if a.out.endswith(('.mp4', '.gif')):
        video(a.out, q[keep], t=t[keep], speed=a.speed, **kw)
    else:
        kw['background'] = None if a.transparent else 'white'
        strip(a.out, q[keep], n=a.strip, **kw) if a.strip else figure(a.out, q[keep], poses=a.poses, **kw)


if __name__ == '__main__':
    main()
