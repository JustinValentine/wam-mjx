"""Orthographic WAM renderer shared by the stills and both recorded-motion views."""
from math import cos, radians, sin, tan
from pathlib import Path
import subprocess
import tempfile

import mujoco
import numpy as np

from . import gripper, palettes, style


# Bare force-sensor swing-up assembly. Unknown attachments still use MuJoCo.
POLE = {'plate': 'plinth', 'post': 'wrist', 'yoke_lo': 'tool', 'yoke_lo2': 'tool',
        'cross': 'wrist', 'yoke_up': 'tool', 'tube': 'steel', 'top_weight': 'palm'}


def has_gripper(model):
    """The Robotiq gripper of look/gripper.py is on the tool."""
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'gripper_base') >= 0


def palette_for(model):
    """Only select the arm renderer for scenes it can draw without dropping objects."""
    meshes = set(style.PART)
    geom = mujoco.mjtGeom
    expected = {'floor': geom.mjGEOM_PLANE, 'look_ground': geom.mjGEOM_PLANE, 'tool': geom.mjGEOM_CYLINDER}
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'look_edge') >= 0:
        expected.update(dict.fromkeys(('look_edge', 'look_dial', 'look_seat'), geom.mjGEOM_CYLINDER))
    for mount in style.MOUNT_HEIGHT:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, f'look_{mount}_plinth') >= 0:
            meshes.update(f'look_{mount}_{part}' for part in style.mount_parts(mount))
            break
    nmesh = len(meshes)
    if has_gripper(model):
        meshes |= {'gripper_' + key for key in gripper.MESH}
        pads = [name for name in gripper.SURFACE if name.endswith('_pad')]
        expected.update(dict.fromkeys(pads, geom.mjGEOM_BOX))
        nmesh += len(gripper.SURFACE) - len(pads)
    if {model.mesh(k).name for k in range(model.nmesh)} != meshes:
        return None
    if model.ngeom == nmesh + len(expected) + len(POLE):
        expected.update(dict.fromkeys(POLE, geom.mjGEOM_CYLINDER))
        expected.update(dict.fromkeys(('post', 'yoke_lo', 'yoke_lo2'), geom.mjGEOM_BOX))
    if model.ngeom != nmesh + len(expected):
        return None
    if {model.geom(i).name: kind for i, kind in enumerate(model.geom_type)
            if kind != geom.mjGEOM_MESH} != expected:
        return None
    try:
        rgb = np.array([model.mat('look_' + name).rgba[:3] for name in style.SURFACES])
    except KeyError:
        return None
    for name, colors in style.PALETTES.items():
        if np.allclose(rgb, np.array([list(bytes.fromhex(c)) for c in colors])/255, atol=6e-6):
            return name
    return None


def _bottom(model, data, g):
    z = data.geom_xpos[g, 2]
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return z - model.geom_size[g, 1]                     # upright mounting disc
    k = model.geom_dataid[g]
    start = model.mesh_vertadr[k]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[k]]
    return z + (vertices @ data.geom_xmat[g, 6:]).min()


def camera_parameters(camera, fovy):
    """Project a free camera's look-at point onto the paper renderer's screen axes."""
    if camera.type != mujoco.mjtCamera.mjCAMERA_FREE:
        raise ValueError('Use the Filament or classic renderer for named and tracking cameras.')
    az = camera.azimuth - 180
    a, e = radians(az), radians(-camera.elevation)
    x, y, z = camera.lookat
    dx = y*cos(a) - x*sin(a)
    dy = z*cos(e) - (x*cos(a) + y*sin(a))*sin(e)
    span = 2 * camera.distance * tan(radians(fovy)/2)
    return az, tan(e), dx, dy, span


class Renderer:
    def __init__(self, model, width, height, ss=2, samples=3, white=None):
        """white: a pure white background without the floor's shading (default: only with the pole)."""
        name = palette_for(model)
        if name is None:
            raise ValueError('The paper renderer needs an unmodified WAM scene and a known palette.')
        self.model = model
        self.width, self.height = width, height
        self.ss, self.samples = ss, samples
        colors = np.array([list(bytes.fromhex(c)) for c in style.PALETTES[name]])
        self.materials = {}
        pole = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'top_weight') >= 0
        self.white = pole if white is None else white
        if pole:
            surfaces = (*style.SURFACES, 'steel')
            self.materials = {part: surfaces.index(surface) for part, surface in POLE.items()}
            colors = np.vstack([colors, [150, 157, 183]])
        for geom, rgb in palettes.mount_colors(model).items():
            self.materials[geom] = len(colors)
            colors = np.vstack([colors, rgb])
        self.linear = ((colors/255.)**2.2).astype(np.float32)
        # Use the lowest fixed part, even if a moving tool dips below the mount.
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        fixed = [g for g in range(model.ngeom) if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
                 and model.body_weldid[model.geom_bodyid[g]] == 0]
        self.floor = np.float32(min(_bottom(model, data, g) for g in fixed))
        self.tmp = tempfile.TemporaryDirectory()
        self.exe = Path(self.tmp.name)/'illustration'
        subprocess.run(['c++', '-O3', '-std=c++20', '-pthread', str(palettes.HERE/'illustration.cpp'),
                        '-o', str(self.exe)], check=True)

    def render(self, data, camera):
        if isinstance(camera, mujoco.MjvCamera):
            camera = camera_parameters(camera, self.model.vis.global_.fovy)
        cmd = [str(self.exe), *map(str, camera)]
        if self.white:
            cmd.append('--white')
        mesh = palettes.geometry(self.model, data=data, materials=self.materials)
        header = np.array([self.width, self.height, self.ss, self.samples, len(mesh), len(self.linear), 1], np.int32)
        params = header.tobytes()+self.floor.tobytes()+mesh.tobytes()+self.linear.tobytes()
        rgb = subprocess.run(cmd, input=params, stdout=subprocess.PIPE, check=True).stdout
        return np.frombuffer(rgb, dtype=np.uint8).reshape(self.height, self.width, 3).copy()

    def close(self):
        self.tmp.cleanup()
