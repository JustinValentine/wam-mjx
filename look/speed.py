"""Kinematic surface speed at frame zero of look.figure, in metres per second."""
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image

from look import figure, render, style
from wam_sim import mjcf

LIMIT = .25
INTERVAL = .01
# Samples of the surface-speed colour map, from stationary to 0.25 m/s.
PALETTE = np.array([[57, 66, 113], [72, 79, 153], [111, 53, 142], [181, 50, 115],
                    [231, 68, 64], [249, 121, 38], [255, 180, 50], [255, 227, 119], [255, 251, 212]])


def colour(speed):
    t = np.linspace(0, LIMIT, len(PALETTE))
    return np.stack([np.interp(speed, t, channel) for channel in PALETTE.T], axis=-1)


def velocity_map(points, twist):
    """Project velocities into the plane normal to the rigid body's angular velocity.
    Velocity varies affinely over each triangle, so UV interpolation is exact.
    The third component is constant and is included in the texture.
    """
    w, v = twist[:3], twist[3:]
    axis = w / np.linalg.norm(w) if w.any() else np.array([0., 0., 1.])
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    velocities = v + np.cross(w, points)
    uv = velocities @ np.stack([u, np.cross(axis, u)]).T
    axial = v @ axis
    np.testing.assert_allclose(np.linalg.norm(velocities, axis=1),
                               np.sqrt((uv*uv).sum(axis=1) + axial**2), atol=1e-10)
    if np.linalg.norm(velocities, axis=1).max() >= LIMIT:
        raise ValueError('The figure requires a larger colour range.')
    return .5 + uv / (2*LIMIT), axial


def texture(path, axial, size=1024):
    axis = ((np.arange(size) + .5) / size - .5) * 2*LIMIT
    speed = np.sqrt(axis[:, None]**2 + axis**2 + axial**2)
    rgb = colour(speed)
    level = np.rint(speed / INTERVAL)
    line = np.clip(1.2 - abs(speed-level*INTERVAL)/.00043, 0, 1) * (level > 0)
    Image.fromarray((rgb + (255-rgb)*line[..., None]*.75).astype(np.uint8)).save(path)


def cylinder(radius, half):
    # A drawing copy of the tool primitive, with a separate normal on each end cap.
    n = 96
    lines = []
    for z in (-half, half):
        for a in np.arange(n) * 2*np.pi/n:
            lines.append(f'v {radius*np.cos(a)} {radius*np.sin(a)} {z}')
    for a in np.arange(n) * 2*np.pi/n:
        lines.append(f'vn {np.cos(a)} {np.sin(a)} 0')
    lines.extend(['vn 0 0 -1', 'vn 0 0 1'])
    for i in range(1, n+1):
        j = i % n + 1
        lines.append(f'f {i}//{i} {j}//{j} {j+n}//{j}')
        lines.append(f'f {i}//{i} {j+n}//{j} {i+n}//{i}')
        if 1 < i < n:
            lines.append(f'f 1//{n+1} {j}//{n+1} {i}//{n+1}')
            lines.append(f'f {1+n}//{n+2} {i+n}//{n+2} {j+n}//{n+2}')
    return lines


def illustrated_model(folder):
    raw = mjcf.build(meshes=True)
    q, _ = figure.motion(mujoco.MjModel.from_xml_string(raw))
    xml = style.restyle(raw)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:] = q[0]
    data.qvel[:] = (q[1] - q[-1]) * 15   # centred difference at 30 fps
    mujoco.mj_forward(model, data)
    root = ET.fromstring(xml)
    asset = root.find('asset')
    world = root.find('worldbody')
    world.remove(world.find("geom[@name='look_ground']"))
    fog = root.find("custom/numeric[@name='filament.fog.enabled']")
    if fog is not None:
        fog.set('data', '0')
    root.find("custom/numeric[@name='filament.cg.exposure']").set('data', '1.12')
    sky = asset.find("texture[@name='look_sky']")
    sky.attrib.update(rgb1='1 1 1', rgb2='1 1 1')
    root.find("custom/numeric[@name='filament.clear_color']").set('data', '1 1 1 1')
    root.find("visual/rgba").set('haze', '1 1 1 1')
    for i in range(model.ngeom):
        g = model.geom(i)
        idx = g.dataid[0]
        if g.name == 'tool':
            name = 'tip'
            lines = cylinder(*g.size[:2])
            geom = world.find(".//geom[@name='tool']")
            geom.attrib.update(type='mesh', mesh=name, contype='0', conaffinity='0')
            del geom.attrib['size']
            mesh = ET.SubElement(asset, 'mesh', name=name)
            points_transform = lambda v: v
        elif g.type[0] == mujoco.mjtGeom.mjGEOM_MESH:
            name = model.mesh(idx).name
            mesh = asset.find(f"mesh[@name='{name}']")
            geom = world.find(f".//geom[@mesh='{name}']")
            lines = (Path(mjcf.MESHES) / mesh.get('file')).read_text().splitlines()
            rot = np.empty(9)
            mujoco.mju_quat2Mat(rot, model.mesh_quat[idx])
            points_transform = lambda v: (v - model.mesh_pos[idx]) @ rot.reshape(3, 3)
        else:
            continue
        points = np.array([line.split()[1:] for line in lines if line.startswith('v ')], float)
        twist = np.empty(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, i, twist, 1)
        uv, axial = velocity_map(points_transform(points), twist)
        path = folder / (name + '.obj')
        with path.open('w') as file:
            np.savetxt(file, uv, fmt='vt %.10g %.10g')
            for line in lines:
                if line.startswith('f '):
                    line = 'f ' + ' '.join(x.replace('//', '/' + x.split('/')[0] + '/') for x in line.split()[1:])
                print(line, file=file)
        mesh.set('file', str(path))
        tex = path.with_suffix('.png')
        texture(tex, axial)
        ET.SubElement(asset, 'texture', name=name, type='2d', file=str(tex), colorspace='sRGB')
        ET.SubElement(asset, 'material', name=name, texture=name, roughness='.58', specular='.17')
        geom.attrib.update(material=name, rgba='1 1 1 1')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')), q[0]


def draw(width=2400, height=1800, ss=2, backend='filament'):
    with tempfile.TemporaryDirectory() as tmp:
        m, pose = illustrated_model(Path(tmp))
    d = mujoco.MjData(m)
    d.qpos[:] = pose
    mujoco.mj_forward(m, d)
    with render.Renderer(m, width, height, backend, ss=ss) as r:
        return r.render(d, figure.CAMERA)


def legend(path):
    """Self-contained illustration with a vector scale for typesetting."""
    import base64
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    stops = ''.join(f'<stop offset="{i/(len(PALETTE)-1)}" stop-color="rgb({r},{g},{b})"/>'
                    for i, (r, g, b) in enumerate(PALETTE))
    labels = ''.join(f'<text x="{i*60}" y="57">{i*5}</text>' for i in range(6))
    ticks = ''.join(f'<path d="M {i*12} 22 v {8 if i % 5 == 0 else 4}" stroke="#31334d"/>'
                    for i in range(26))
    path.with_suffix('.svg').write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 960 720" width="960" height="720">
<title>Instantaneous surface speed of the WAM during a prescribed motion</title>
<desc>Colour represents linear speed. Thin contours occur every centimetre per second. The mounting plate is excluded.</desc>
<defs><linearGradient id="scale">{stops}</linearGradient></defs>
<image width="960" height="720" xlink:href="data:image/png;base64,{data}"/>
<g transform="translate(545 509)" fill="#27283c" font-family="Helvetica,Arial,sans-serif">
<text y="-21" font-size="27" font-weight="500">Surface speed (cm/s)</text>
<rect width="300" height="22" fill="url(#scale)"/>
{ticks}<g font-size="23" text-anchor="middle">{labels}</g>
</g></svg>''')


if __name__ == '__main__':
    Path(figure.OUT).mkdir(exist_ok=True)
    path = Path(figure.OUT) / 'surface_speed.png'
    render.save(draw(), str(path))
    legend(path)
