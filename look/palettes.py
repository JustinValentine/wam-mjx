"""Render the cleaned arm as matched orthographic illustrations with python -m look.palettes."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import mujoco
import numpy as np
from PIL import Image

from . import style
from wam_sim import mjcf

HERE = Path(__file__).resolve().parent
OUT = HERE / 'out' / 'palettes'
POSE = [.617387, .736324, .108475, 1.498618, -.290825, -.292737, 0.]


def cylinder(radius, half, count=192):
    angle = np.arange(count) * (2*np.pi/count)
    normals = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(count)))
    up = np.tile([0., 0., 1.], (count, 1))
    low, high = normals*radius - up*half, normals*radius + up*half
    after = lambda a: np.roll(a, -1, axis=0)
    def tri(a, b, c):
        return np.stack((a, b, c), axis=1)
    return (np.concatenate([tri(low, after(low), high), tri(high, after(low), after(high)),
                            tri(-up*half, after(low), low), tri(up*half, high, after(high))]),
            np.concatenate([tri(normals, after(normals), normals), tri(normals, after(normals), after(normals)),
                            tri(-up, -up, -up), tri(up, up, up)]))


def box(size):
    """Twelve triangles with separate normals for the six flat faces."""
    faces, normals = [], []
    for axis in range(3):
        n, u, v = np.roll(np.eye(3), -axis, axis=0)
        for sign in (-1, 1):
            a, b, c, d = [(sign*n + x*u + y*sign*v)*size
                          for x, y in [(-1,-1), (1,-1), (1,1), (-1,1)]]
            faces.extend([[a,b,c], [a,c,d]])
            normals.extend([[sign*n]*3]*2)
    return np.array(faces), np.array(normals)


def mount_colors(model):
    """Mount colours are extra entries after the arm palette, in geometry order."""
    return {model.geom(i).name: model.mat_rgba[mat, :3] * 255 for i, mat in enumerate(model.geom_matid)
            if mat >= 0 and model.mat(mat).name.startswith('look_mount_')}


def geometry(model=None, pose=POSE, *, data=None, materials=None, mesh_materials=None):
    if model is None:
        model = mujoco.MjModel.from_xml_string(style.restyle(mjcf.build(meshes=True)))
    if data is None:
        data = mujoco.MjData(model)
        data.qpos[:len(pose)] = pose
        mujoco.mj_forward(model, data)
    if materials is None:
        materials = {name: i for i, name in enumerate(mount_colors(model), len(style.SURFACES))}
    batches = []
    for i in range(model.ngeom):
        geom = model.geom(i)
        mesh_name = None
        if geom.type[0] == mujoco.mjtGeom.mjGEOM_MESH:
            k = geom.dataid[0]
            mesh_name = model.mesh(k).name
            start = model.mesh_faceadr[k]
            faces = slice(start, start+model.mesh_facenum[k])
            v = model.mesh_vert[model.mesh_vertadr[k]+model.mesh_face[faces]]
            n = model.mesh_normal[model.mesh_normaladr[k]+model.mesh_facenormal[faces]]
        elif geom.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            v, n = cylinder(*geom.size[:2])
        elif geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX:
            v, n = box(geom.size)
        else:
            continue
        rot = data.geom_xmat[i].reshape(3, 3)
        v, n = v @ rot.T + data.geom_xpos[i], n @ rot.T
        if materials and geom.name in materials:
            index = materials[geom.name]
        elif mesh_materials and mesh_name in mesh_materials:
            index = mesh_materials[mesh_name]
        else:
            index = style.SURFACES.index(model.mat(geom.matid[0]).name.removeprefix('look_'))
        batches.append(np.column_stack((v.reshape(-1, 9), n.reshape(-1, 9),
                                        np.full(len(v), index))))
    return np.concatenate(batches).astype(np.float32)


def _batch():
    # Trace once for every palette. A mesh may change colour groups between
    # styles (e.g. the shoulder cover), so keep one extra slot per arm mesh.
    slots = {mesh: i for i, mesh in enumerate(style.PART, len(style.SURFACES))}
    rows = []
    for name, colors in style.PALETTES.items():
        by_part = dict(zip(style.SURFACES, colors))
        parts = style.arm_parts(name)
        row = [*colors, *(by_part[parts[mesh]] for mesh in slots)]
        rows.append([list(bytes.fromhex(c)) for c in row])
    return geometry(mesh_materials=slots), np.array(rows)


def render(width, ss, samples, dest):
    dest.mkdir(exist_ok=True, parents=True)
    height = width*3//4
    mesh, palettes = _batch()
    floor = mesh[:, [2,5,8]].min()
    linear = ((palettes/255.)**2.2).astype(np.float32)
    header = np.array([width,height,ss,samples,len(mesh),linear.shape[1],len(palettes)], np.int32)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/'illustration'
        subprocess.run(['c++','-O3','-std=c++20', '-pthread', str(HERE/'illustration.cpp'), '-o', str(exe)], check=True)
        params = header.tobytes()+floor.tobytes()+mesh.tobytes()+linear.tobytes()
        out = subprocess.run([str(exe)], input=params, stdout=subprocess.PIPE, check=True).stdout
    images = np.frombuffer(out, dtype=np.uint8).reshape(len(palettes),height,width,3)
    for name, rgb in zip(style.PALETTES, images):
        Image.fromarray(rgb).save(dest/(name+'.png'))


def comparison(dest):
    """Lay out the direct renders with labels outside the scene."""
    from PIL import ImageDraw, ImageFont
    count = len(style.PALETTES)
    rows = (count + 1) // 2
    sheet = Image.new('RGB', (1600, 648 * rows), 'white')
    pen = ImageDraw.Draw(sheet)
    label = ImageFont.load_default(size=30)
    for i, (name, palette) in enumerate(style.PALETTES.items()):
        x, y = (i % 2)*800, (i // 2)*648
        if i == count - 1 and count % 2:
            x = 400
        with Image.open(dest / (name+'.png')) as image:
            sheet.paste(image.resize((760,570), Image.Resampling.LANCZOS), (x+20, y+5))
        pen.text((x+100, y+597), name.capitalize(), fill='#202936', font=label, anchor='lm')
        for j, color in enumerate((palette[0], palette[1], palette[3], palette[4])):
            pen.circle((x+560+42*j, y+596), 14, fill='#'+color)
    pen.line([(800, 40), (800, 648 * (count // 2) - 40)], fill='#e6e8eb', width=2)
    for y in range(648, sheet.height, 648):
        pen.line([(40, y), (1560, y)], fill='#e6e8eb', width=2)
    sheet.save(dest/'comparison.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    if args.preview:
        render(640, 1, 12, OUT/'preview')
    else:
        render(2400, 2, 48, OUT)
        comparison(OUT)
