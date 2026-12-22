"""Restyle a WAM MJCF for good-looking renders without touching the physics.

    xml = style.restyle(mjcf.build(meshes=True))

Only visual things are added or changed: materials and rgba, textures, lights,
<visual>, the filament.* render flags in <custom>, and visual-only geoms in the
world (a backdrop and a mount under the base, contype = conaffinity = 0, no
mass). The model's own floor plane keeps every collision attribute; it is only
hidden (alpha 0, group 3, no shadow) so the backdrop can take its place. look/test_look.py
checks that the restyled model steps exactly like the original.
"""
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, 'assets')          # generated textures (procedural, written on first use)

# Barrett CAD mesh -> part of the arm
PART = {'base_link_fine': 'base', 'shoulder_link_fine': 'shell', 'shoulder_pitch_link_fine': 'joint',
        'upper_arm_link_fine': 'shell', 'elbow_link_fine': 'joint', 'forearm_link_fine': 'shell',
        'wrist_yaw_link_fine': 'wrist', 'wrist_pitch_link_fine': 'wrist', 'wrist_palm_link_fine': 'palm'}

# On the real WAM the shoulder covers match the pitch housing, the wrist fork
# matches the aluminium tubes, and the elbow shares the darker wrist hardware.
FACTORY_PART = dict(PART, shoulder_link_fine='joint', elbow_link_fine='wrist', wrist_pitch_link_fine='shell')


def arm_parts(style):
    return FACTORY_PART if style == 'factory' else PART


def _mat(rgb, metallic=0.0, roughness=0.5, specular=0.5, shininess=0.5, reflectance=0.0, emission=0.0):
    """metallic, roughness: Filament (PBR); specular, shininess, reflectance: classic renderer."""
    return dict(rgb=rgb, metallic=metallic, roughness=roughness, specular=specular,
                shininess=shininess, reflectance=reflectance, emission=emission)


# Lights are placed on a sphere about TARGET: azimuth and elevation in degrees, distance in m.
# The hero camera looks from azimuth CAM_AZ (MuJoCo camera azimuth HERO_AZ = CAM_AZ + 180), so
# a key at CAM_AZ - 55 is front left of it and a rim near HERO_AZ is behind the arm.
TARGET = (0.0, 0.0, 0.95)
HERO_AZ = 130.0
CAM_AZ = HERO_AZ - 180.0


def _light(type, az, el, dist, intensity, diffuse, specular=0.3, cutoff=45, bulb=0.5, shadow=True, softness=0.9,
           target=TARGET):
    """intensity: Filament (cd; lux for directional); diffuse, specular: classic renderer."""
    a, e = math.radians(az), math.radians(el)
    t = np.asarray(target, float)
    pos = t + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    d = t - pos
    return dict(type=type, pos=pos, dir=d / np.linalg.norm(d), intensity=intensity, diffuse=diffuse,
                specular=specular, cutoff=cutoff, bulb=bulb, shadow=shadow, softness=softness)


STYLES = {
    # High contrast at column width, with warm accents on the rotating elements.
    'research': dict(
        parts={'shell': _mat((.115, .31, .90), .23, .31, .42, .58),
               'joint': _mat((1, .32, .09), .15, .36, .30, .48),
               'wrist': _mat((.235, .32, .47), .42, .33, .48, .6),
               'palm': _mat((1, .32, .09), .12, .35, .28, .5),
               'base': _mat((.085, .13, .225), .25, .42, .35, .55),
               'tool': _mat((.085, .13, .225), .25, .38, .34, .52),
               'other': _mat((1, 1, 1), 0, .48, .25, .45)},
        backdrop='plane', ground=_mat((1, 1, 1), 0, 1, 0, .1), ground_texture='paper',
        plinth=_mat((.69, .76, .89), .08, .56, .1, .35),
        sky=((.64, .77, .96), (.96, .975, 1)), clear=(.96, .975, 1),
        env=None, env_intensity=24500,
        lights=[_light('directional', -115, 54, 5, 102000, (.55, .52, .51), .36, bulb=1.2, shadow=False),
                _light('directional', 105, 30, 5, 110000, (.34, .39, .5), .65, shadow=False)],
        headlight=((.33, .34, .38), (.18, .18, .19), (.05, .05, .05)), classic_fill=(.14, .15, .19),
        flags={'shadows.type': 'pcss', 'ao.enabled': 1, 'ao.radius': .10, 'ao.strength': 1.3,
               'bloom.enabled': 0, 'cg.tone_mapping': 'pbr_neutral', 'cg.exposure': .55,
               'reflections.enabled': 0, 'vignette.enabled': 0},
        fog=dict(color=(.96, .975, 1), start=3.9, end=7.2)),

    # A diagram-like workcell. Built-in textures keep the viewer XML portable.
    'slate': dict(
        parts={'shell': _mat((.18, .67, .78), .15, .42, .32, .48),
               'joint': _mat((.18, .24, .32), .32, .45, .38, .55),
               'wrist': _mat((.48, .60, .67), .34, .42, .4, .55),
               'palm': _mat((1, .54, .12), .05, .46, .24, .45),
               'base': _mat((.15, .19, .25), .2, .46, .32, .5),
               'tool': _mat((.16, .20, .25), .2, .46, .25, .5),
               'other': _mat((1, 1, 1), 0, .5, .25, .45)},
        backdrop='plane', ground=_mat((1, 1, 1), 0, .95, .01, .1), ground_texture='grid',
        plinth=_mat((.25, .31, .38), .1, .62, .12, .36),
        sky=((.07, .12, .19), (.23, .30, .39)), clear=(.23, .30, .39),
        env=None, env_intensity=17000,
        lights=[_light('directional', -105, 52, 5, 85000, (.64, .62, .58), .38, bulb=.75),
                _light('directional', 108, 32, 5, 66000, (.29, .36, .44), .55, shadow=False)],
        headlight=((.32, .34, .38), (.24, .24, .25), (.05, .05, .05)), classic_fill=(.14, .16, .18),
        flags={'shadows.type': 'pcss', 'ao.enabled': 1, 'ao.radius': .14, 'ao.strength': 1.1,
               'bloom.enabled': 0, 'cg.tone_mapping': 'pbr_neutral', 'cg.exposure': .28,
               'reflections.enabled': 0, 'vignette.enabled': 0},
        fog=dict(color=(.23, .30, .39), start=4.4, end=10.5)),

    # Seamless light-grey cove and drum, satin white arm with brushed-aluminium joints, graphite
    # base; soft key from front left, fill from the studio environment, rim from behind.
    'studio': dict(
        parts={'shell': _mat((.92, .92, .90), 0.0, 0.22, .5, .7),
               'joint': _mat((.80, .81, .83), 1.0, 0.32, .9, .8),
               'wrist': _mat((.80, .81, .83), 1.0, 0.32, .9, .8),
               'palm': _mat((.16, .17, .18), 0.0, 0.45, .4, .5),
               'base': _mat((.13, .135, .14), 0.0, 0.42, .4, .5),
               'tool': _mat((.14, .15, .16), 0.6, 0.38, .6, .6),
               'other': _mat((1, 1, 1), 0.0, 0.45, .4, .5)},
        backdrop='cove', ground=_mat((.68, .69, .70), 0.0, 1.0, .05, .1, emission=.3),
        plinth=_mat((.70, .71, .72), 0.0, 0.8, .1, .2, emission=.3),
        sky=((.93, .93, .94), (.80, .80, .82)), clear=(.80, .80, .82),
        env=dict(base=(.12, .12, .13), top=(.40, .40, .41), boxes=[
            (35, 75, 50, 10, 1.0), (CAM_AZ - 40, 25, 8, 30, 0.6), (CAM_AZ + 40, 25, 8, 30, 0.6)]),
        env_intensity=26000,
        lights=[_light('directional', CAM_AZ - 55, 50, 5, 100000, (.62, .62, .60), .35, bulb=1.0),       # key
                _light('directional', HERO_AZ - 30, 25, 5, 90000, (.30, .32, .36), .6, shadow=False)],    # rim
        headlight=((.25, .25, .25), (.25, .25, .25), (.05, .05, .05)),
        flags={'shadows.type': 'pcss', 'ao.enabled': 1, 'ao.quality': 'ultra', 'ao.radius': 0.25, 'ao.strength': 1.0,
               'bloom.enabled': 0, 'cg.tone_mapping': 'pbr_neutral', 'cg.exposure': 0.6,
               'vignette.enabled': 1, 'vignette.midpoint': 0.8, 'vignette.feather': 0.7},
        fog=None, classic_fill=(.25, .25, .25)),

    # Black stage: glossy dark floor fading to black, satin white arm, black base and drum,
    # a warm spot from above front, two cool rims from behind.
    'dark': dict(
        parts={'shell': _mat((.90, .90, .89), 0.0, 0.25, .5, .7),
               'joint': _mat((.70, .71, .73), 1.0, 0.28, .9, .8),
               'wrist': _mat((.70, .71, .73), 1.0, 0.28, .9, .8),
               'palm': _mat((.06, .06, .065), 0.0, 0.35, .5, .6),
               'base': _mat((.05, .05, .055), 0.0, 0.35, .5, .6),
               'tool': _mat((.07, .07, .08), 0.5, 0.3, .6, .6),
               'other': _mat((1, 1, 1), 0.0, 0.4, .4, .5)},
        backdrop='plane', ground=_mat((.11, .11, .115), 0.0, 0.22, .6, .9, reflectance=.35),
        plinth=_mat((.05, .05, .055), 0.0, 0.28, .5, .7),
        sky=((.02, .02, .025), (.0, .0, .0)), clear=(0, 0, 0),
        env=dict(base=(.01, .01, .012), top=(.06, .06, .07), boxes=[
            (20, 70, 40, 8, 0.9), (-150, 15, 10, 30, 1.0), (150, 15, 10, 30, 1.0)]),
        env_intensity=9000,
        lights=[_light('spot', CAM_AZ - 20, 70, 4.2, 5e6, (.85, .80, .72), .5, 30, 0.25, target=(0.1, 0, 0.6)),  # key
                _light('spot', HERO_AZ - 45, 25, 3.6, 6e6, (.35, .45, .60), .9, 30, 0.2, False),          # rim right
                _light('spot', HERO_AZ + 50, 25, 3.6, 6e6, (.35, .45, .60), .9, 30, 0.2, False)],         # rim left
        headlight=((.04, .04, .04), (.08, .08, .08), (.05, .05, .05)),
        flags={'shadows.type': 'pcss', 'ao.enabled': 1, 'ao.quality': 'ultra', 'ao.radius': 0.25,
               'bloom.enabled': 1, 'bloom.strength': 0.08, 'cg.tone_mapping': 'aces', 'cg.exposure': 0.0,
               'cg.contrast': 1.05, 'vignette.enabled': 1, 'vignette.midpoint': 0.45, 'vignette.feather': 0.5},
        fog=dict(color=(0, 0, 0), start=4.0, end=9.0), classic_fill=(.05, .05, .05)),

    # Modern lab: pale epoxy floor with faint tiles, cool grey haze, graphite arm with white
    # joint housings and a signal-orange tool.
    'lab': dict(
        parts={'shell': _mat((.20, .21, .22), 0.0, 0.40, .45, .55),
               'joint': _mat((.90, .90, .89), 0.0, 0.32, .45, .6),
               'wrist': _mat((.90, .90, .89), 0.0, 0.32, .45, .6),
               'palm': _mat((.20, .21, .22), 0.0, 0.40, .45, .55),
               'base': _mat((.12, .125, .13), 0.0, 0.45, .4, .5),
               'tool': _mat((.95, .42, .10), 0.0, 0.40, .5, .5),
               'other': _mat((1, 1, 1), 0.0, 0.45, .4, .5)},
        backdrop='plane', ground=_mat((1, 1, 1), 0.0, 0.35, .3, .6), ground_texture='tiles',
        plinth=_mat((.85, .86, .87), 0.0, 0.5, .2, .3),
        sky=((.86, .88, .90), (.74, .76, .79)), clear=(.80, .82, .85),
        env=dict(base=(.18, .19, .20), top=(.60, .62, .65), boxes=[
            (0, 80, 70, 6, 1.0), (90, 80, 70, 6, 1.0), (-60, 10, 40, 12, 0.5)]),
        env_intensity=20000,
        lights=[_light('spot', CAM_AZ - 50, 55, 4.5, 5e6, (.55, .55, .55), .35, 55, 0.8),            # key
                _light('spot', HERO_AZ - 40, 35, 4.0, 2.5e6, (.2, .22, .25), .4, 45, 0.4, False)],           # rim
        headlight=((.25, .25, .27), (.2, .2, .2), (.05, .05, .05)),
        flags={'shadows.type': 'pcss', 'ao.enabled': 1, 'ao.quality': 'ultra', 'ao.radius': 0.3,
               'cg.tone_mapping': 'pbr_neutral', 'cg.exposure': 0.5, 'vignette.enabled': 1, 'vignette.midpoint': 0.8,
               'vignette.feather': 0.7},
        fog=dict(color=(.80, .82, .85), start=4.0, end=11.0)),
}


# Shared by the live viewer and the offline illustrations. Values are sRGB.
SURFACES = ('shell', 'joint', 'wrist', 'palm', 'base', 'tool', 'plinth')
from .gripper import SURFACE as GRIPPER  # noqa: E402  the gripper's parts by geom name (look/gripper.py)
PALETTES = {
    'jade':      ('25988D', 'E8DAC0', '426069', 'E8AD63', '253F49', '253F49', 'B8C9C8'),
    'vermilion': ('E45132', '593941', '654E53', 'FFB581', '332D38', '39303A', 'D7C6BE'),
    'iris':      ('7764CF', 'C6BDF3', '55558B', 'FFC35C', '303059', '393760', 'C7CBE6'),
    'porcelain': ('E2E2DD', '2467AB', '347DB8', '54BBD0', '233752', '203C61', 'B7C9D8'),
    'cobalt':    ('3B70D4', 'B1D2FF', '344978', 'FFB749', '192E57', '233B68', 'BED0EA'),
    'mint':      ('66C5AA', '234D60', '396777', 'FFA354', '173446', '213F54', 'BDD4D6'),
    'fern':      ('438562', 'BFE0A7', '395C59', 'FFBF5A', '1B3439', '214243', 'BDD1C6'),
    'saffron':   ('F3AC37', '3C4266', '525F7D', 'FFCA62', '24263F', '282D51', 'CCCBD3'),
    'rose':      ('C14B72', 'F5BBCF', '773A5E', 'FFD262', '3D233F', '492C4B', 'DEC5D2'),
    'titanium':  ('A7B5C6', '354458', '54677F', 'FA7942', '202B3C', '263548', 'C1CBD5'),
    'factory':   ('C6C9CC', '9FA3A6', '55585A', '969B9F', 'B8B9B9', '282A30', 'C9CED0'),
}
DEFAULT_STYLE = 'iris'
PLATE_STYLES = {'research', *PALETTES}
# Heights below the WAM mounting face, in metres. Each mesh shares the frame of joint 1.
MOUNT_HEIGHT = {'plate': .028, 'pedestal': .270, 'barrett': .700}
MOUNTS = ('none', 'disc', *MOUNT_HEIGHT)
ALUMINIUM = '#A5ACB2'


def mount_parts(mount):
    return ('plinth', 'base', 'fittings') if mount == 'barrett' else ('plinth', 'base')


def _mount_materials(mount, color):
    """Separate materials keep the support independent of the arm's seven palette entries."""
    if color is None:
        if mount != 'barrett':
            return {}
        color = ALUMINIUM
    if isinstance(color, str):
        from PIL import ImageColor
        if len(color) == 6 and all(c in '0123456789abcdefABCDEF' for c in color):
            color = '#' + color
        color = np.array(ImageColor.getrgb(color)[:3]) / 255
    rgb = np.asarray(color, float)
    if rgb.shape != (3,) or not np.all((0 <= rgb) & (rgb <= 1)):
        raise ValueError('mount_color must be a colour name, hex code or RGB triple in [0, 1]')
    materials = {'plinth': _mat(rgb, .65, .40, .38, .36),
                 'base': _mat((.16, .17, .18), 0, .82, .07, .12)}
    if mount == 'barrett':
        materials['fittings'] = _mat(rgb * .72, .55, .47, .26, .35)
    return materials


def palette_style(colors):
    surfaces = {name: _mat(tuple(c/255 for c in bytes.fromhex(rgb)), .04, .49, .22, .42)
                for name, rgb in zip(SURFACES, colors)}
    plinth = surfaces.pop('plinth')
    surfaces['other'] = _mat((1, 1, 1))
    return dict(STYLES['research'], parts=surfaces, plinth=plinth,
                ground_texture=None, ground=_mat((.79, .80, .82), 0, 1, .01, .12),
                clear=(1, 1, 1), sky=((.92, .95, .99), (1, 1, 1)),
                fog=dict(color=(1, 1, 1), start=3.6, end=6.6),
                headlight=((.38, .38, .39), (.16, .16, .16), (.02, .02, .02)),
                classic_fill=(.12, .12, .12),
                lights=[_light('directional', -105, 57, 5, 89000, (.53, .51, .49), .31, shadow=False),
                        _light('directional', 96, 32, 5, 82400, (.27, .30, .35), .4, shadow=False)])


STYLES.update({name: palette_style(colors) for name, colors in PALETTES.items()})

# Satin metal around the painted shoulder covers in the live viewer.
for part in ('shell', 'wrist', 'palm', 'base'):
    STYLES['factory']['parts'][part].update(metallic=.62, roughness=.37, specular=.42, shininess=.48)
STYLES['factory']['fog'] = None

# Keep the live viewer and scenes with extra task objects close to the paper
# renderer. No distance fog on Iris: it was bleaching the violet far links.
iris = STYLES['iris']
iris.update(
    sky=((1, 1, 1), (1, 1, 1)), fog=None,
    ground=_mat((1, 1, 1), 0, 1, 0, .1, emission=1.0),
    env_intensity=16600, env_colors=('.72 .665 .80', '.20 .16 .25'),
    headlight=((.45, .45, .45), (.21, .21, .21), (.025, .025, .025)),
    classic_fill=(.07, .07, .07),
    lights=[_light('directional', -110, 57, 5, 99000, (.53,)*3, .4, shadow=False),
            _light('directional', 91, 32, 5, 79000, (.235,)*3, .4, shadow=False)],
    flags={**iris['flags'], 'cg.exposure': .32, 'cg.saturation': 1.33, 'cg.contrast': 1.06})



# ---------------------------------------------------------------- procedural textures

# OpenGL cube faces (MuJoCo file order); world = (x_gl, -z_gl, y_gl), checked by rendering
_FACES = {'right': lambda s, t: (np.ones_like(s), -t, -s), 'left': lambda s, t: (-np.ones_like(s), -t, s),
          'up': lambda s, t: (s, np.ones_like(s), t), 'down': lambda s, t: (s, -np.ones_like(s), -t),
          'front': lambda s, t: (s, -t, np.ones_like(s)), 'back': lambda s, t: (-s, -t, -np.ones_like(s))}


def _env_radiance(d, env):
    """Studio environment in linear RGB for world directions d (..., 3): a dark room brighter
    overhead, plus soft-edged rectangular softboxes (azimuth, elevation, half-width,
    half-height in degrees, brightness)."""
    z = d[..., 2]
    up = np.clip(z, 0, 1)[..., None]
    L = np.asarray(env['base']) * (1 - up) + np.asarray(env['top']) * up
    az = np.degrees(np.arctan2(d[..., 1], d[..., 0]))
    el = np.degrees(np.arcsin(np.clip(z, -1, 1)))
    for a0, e0, hw, hh, b in env['boxes']:
        da = (az - a0 + 180) % 360 - 180
        da = da * np.cos(np.radians(np.clip(el, -89, 89))) if e0 < 60 else da   # strips stay strips
        if e0 >= 60:        # overhead panel: measure in the tangent plane at its centre
            c = np.array([math.cos(math.radians(e0)) * math.cos(math.radians(a0)),
                          math.cos(math.radians(e0)) * math.sin(math.radians(a0)), math.sin(math.radians(e0))])
            u = np.cross([0, 0, 1], c); u /= np.linalg.norm(u)
            v = np.cross(c, u)
            dc = d @ c
            ok = dc > 0.2
            px = np.degrees(np.arctan2(d @ u, dc))
            py = np.degrees(np.arctan2(d @ v, dc))
            m = ok * _soft(px, hw) * _soft(py, hh)
        else:
            m = _soft(da, hw) * _soft(el - e0, hh)
        L = L + b * m[..., None]
    return L


def _soft(x, h, edge=0.3):
    return np.clip((h - np.abs(x)) / (edge * h) + 0.5, 0, 1)


def _write_env(name, env, n=256):
    """Six PNG faces, stored linear: Filament (MuJoCo 4.1) builds no roughness mip chain for an
    sRGB cube, so an sRGB environment gives mirror-sharp reflections on every material."""
    import hashlib
    os.makedirs(GEN, exist_ok=True)
    name = '%s_%s' % (name, hashlib.md5(repr(env).encode()).hexdigest()[:6])
    paths = {}
    c = (np.arange(n) + 0.5) / n * 2 - 1
    s, t = np.meshgrid(c, c)
    for face, f in _FACES.items():
        p = os.path.join(GEN, '%s_env_%s.png' % (name, face))
        paths[face] = p
        if os.path.exists(p):
            continue
        xg, yg, zg = f(s, t)
        d = np.stack([xg, -zg, yg], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        from PIL import Image
        Image.fromarray((np.clip(_env_radiance(d, env), 0, 1) * 255 + 0.5).astype(np.uint8)).save(p)
    return paths


def _write_tiles(n=1024, tiles=4, seed=3):
    """Pale epoxy floor: faint seams every 1/tiles of the image and low-contrast mottling."""
    p = os.path.join(GEN, 'floor_tiles.png')
    if os.path.exists(p):
        return p
    os.makedirs(GEN, exist_ok=True)
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n))
    for k, a in ((8, .5), (32, .3), (128, .2)):           # value noise, three octaves
        g = rng.standard_normal((k, k))
        g = np.kron(g, np.ones((n // k, n // k)))
        from scipy.ndimage import gaussian_filter
        img += a * gaussian_filter(g, n / k / 2, mode='wrap')
    img = 0.80 + 0.012 * img / img.std()
    x = np.arange(n) % (n // tiles)
    seam = (x < 2) | (x >= n // tiles - 1)
    img[:, seam] -= 0.06
    img[seam, :] -= 0.06
    rgb = np.stack([img * 0.985, img * 0.99, img], -1)
    from PIL import Image
    Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(p)
    return p


# ---------------------------------------------------------------- backdrop geometry

def _cove_mesh(r0=3.6, rf=1.8, height=7.0, nseg=256, ring=0.12):
    """A seamless studio cove, revolved about z: flat floor out to r0, a quarter-circle fillet
    of radius rf, then a vertical wall. Normals face the inside. Dense, since the classic
    renderer lights per vertex."""
    prof = [(0.0, 0.0, 0.0, 1.0)]                                  # (r, z, nr, nz)
    for r in np.arange(ring, r0, ring):
        prof.append((r, 0.0, 0.0, 1.0))
    for a in np.linspace(0, math.pi / 2, 24):
        prof.append((r0 + rf * math.sin(a), rf * (1 - math.cos(a)), -math.sin(a), math.cos(a)))
    for z in np.linspace(rf, height, 8)[1:]:
        prof.append((r0 + rf, z, -1.0, 0.0))
    th = np.linspace(0, 2 * math.pi, nseg, endpoint=False)
    V, N, T = [], [], []
    for r, z, nr, nz in prof:
        for a in th:
            V.append((r * math.cos(a), r * math.sin(a), z))
            N.append((nr * math.cos(a), nr * math.sin(a), nz))
            T.append((r * math.cos(a) / 4, r * math.sin(a) / 4))
    F = []
    for i in range(len(prof) - 1):
        for j in range(nseg):
            a, b = i * nseg + j, i * nseg + (j + 1) % nseg
            c, d = a + nseg, b + nseg
            F += [(a, d, b), (a, c, d)]           # counter-clockwise seen from inside
    return np.array(V), np.array(N), np.array(T), np.array(F)


def _fmt12(a):
    return ' '.join('%.12g' % x for x in np.ravel(a))


def _fmt(a):
    return ' '.join('%.5g' % x for x in np.ravel(a))


# ---------------------------------------------------------------- restyle

def _probe(xml):
    """From the compiled original: the base mesh's lowest point (world z) and its x, y bounds,
    and the model's extent and centre (kept, so the viewer and classic renderer frame it as before)."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    out = dict(meansize=m.stat.meansize, extent=m.stat.extent, center=m.stat.center.copy(), base=None)
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.mesh(m.geom_dataid[g]).name == 'base_link_fine':
            a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
            v = m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            out['center_xy'] = d.xpos[m.geom_bodyid[g], :2].copy()
            out['base'] = v[:, 2].min(), v[:, :2].min(0), v[:, :2].max(0)
    return out


def clean_visuals(xml):
    """Use the matching welded OBJ files only for the bundled Barrett visual meshes."""
    root = ET.fromstring(xml)
    compiler = root.find('compiler')
    if compiler is None:
        return xml
    meshdir = compiler.get('meshdir', '')
    bundled = os.path.realpath(os.path.join(HERE, '..', 'models', 'meshes'))
    if not os.path.isdir(bundled):
        bundled = os.path.realpath(os.path.join(HERE, '..', 'assets', 'meshes'))
    if os.path.realpath(meshdir) != bundled:
        return xml
    for mesh in root.findall('asset/mesh'):
        name = mesh.get('name')
        if name in PART and mesh.get('file') == name + '.stl':
            mesh.set('file', 'clean/' + name + '.obj')
    return ET.tostring(root, encoding='unicode')


def restyle(xml, style=DEFAULT_STYLE, plinth=True, width=1920, height=1080, *, mount=None, mount_color=None):
    """Return XML with a named entry in STYLES. xml: from wam_sim.mjcf.build
    or a task built on it. mount overrides the style's default support. Use
    False or 'none' for the bare robot, or a name in MOUNTS. plinth=False
    still suppresses the default mount. mount_color tints the metal independently.
    The model's floor must be the geom named 'floor'."""
    if mount is False or (mount is None and not plinth):
        mount = 'none'
    if mount is True:
        mount = 'disc'
    if mount is not None and mount not in MOUNTS:
        raise ValueError('mount must be one of ' + ', '.join(MOUNTS))
    S = STYLES[style]
    probe = _probe(xml)
    xml = clean_visuals(xml)
    bottom = probe['base'] if mount != 'none' else None
    root = ET.fromstring(xml)
    st = root.find('statistic')
    if st is None:
        st = ET.SubElement(root, 'statistic')
    st.set('meansize', repr(float(probe['meansize'])))
    st.set('extent', '%.12g' % probe['extent'])              # the added backdrop would change it
    center = probe['center'].copy()
    if style in PLATE_STYLES and probe['base'] is not None:
        center[2] = probe['base'][0] + .64 - MOUNT_HEIGHT.get(mount, 0) / 2
    st.set('center', _fmt12(center))
    asset = root.find('asset')
    if asset is None:
        asset = ET.SubElement(root, 'asset')
    world = root.find('worldbody')

    # materials
    def add_mat(name, m, texture=None, texrepeat=None):
        a = dict(name=name, rgba='%s 1' % _fmt(m['rgb']), metallic='%g' % m['metallic'],
                 roughness='%g' % m['roughness'], specular='%g' % m['specular'],
                 shininess='%g' % m['shininess'], reflectance='%g' % m['reflectance'])
        if m['emission']:
            a['emission'] = '%g' % m['emission']
        if texture:
            a['texture'] = texture
            a['texuniform'] = 'true'
            a['texrepeat'] = texrepeat
        ET.SubElement(asset, 'material', a)
    for part, m in S['parts'].items():
        add_mat('look_' + part, m)

    # environment (image light + reflections) and skybox
    if S['env'] is None:
        top, bottom_rgb = S.get('env_colors', ('.65 .74 .88', '.18 .22 .28'))
        ET.SubElement(asset, 'texture', dict(name='look_env', type='cube', builtin='gradient',
                                             rgb1=top, rgb2=bottom_rgb, width='128', height='128'))
    else:
        env = _write_env(style, S['env'])
        ET.SubElement(asset, 'texture', dict(name='look_env', type='cube', colorspace='linear',
                                             **{'file' + f: p for f, p in env.items()}))
    s1, s2 = S['sky']
    ET.SubElement(asset, 'texture', dict(name='look_sky', type='skybox', builtin='gradient',
                                         rgb1=_fmt(s1), rgb2=_fmt(s2), width='512', height='512'))

    # geoms: arm meshes by part; the tool; anything else visible gets a neutral material
    parts = arm_parts(style)
    for g in root.iter('geom'):
        rgba = g.get('rgba')
        if g.get('name') == 'floor':
            g.set('rgba', '0 0 0 0')           # hidden (group 3 is off by default); the backdrop is drawn instead
            g.set('castshadow', 'false')
            g.set('group', '3')
            continue
        if rgba is not None and float(rgba.split()[3]) == 0:
            continue                          # invisible on purpose (e.g. collision ribs)
        part = parts.get(g.get('mesh')) or ('tool' if g.get('name') == 'tool' else None) or GRIPPER.get(g.get('name'))
        if g.get('name') == 'forearm_end':
            part = 'shell'
        if part:
            m = S['parts'][part]
            g.set('material', 'look_' + part)
            g.set('rgba', '%s 1' % _fmt(m['rgb']))     # geom rgba wins over the material's
        elif g.get('material') is None:
            g.set('material', 'look_other')
            if rgba is None:
                g.set('rgba', '.85 .85 .83 1')     # the model's default class colour

    # backdrop: visual only
    vis = dict(contype='0', conaffinity='0', group='1')
    bg = dict(vis, castshadow='false')
    tex = S.get('ground_texture')
    if tex == 'tiles':
        ET.SubElement(asset, 'texture', dict(name='look_tiles', type='2d', file=_write_tiles(), colorspace='sRGB'))
    if tex == 'paper':
        ET.SubElement(asset, 'texture', dict(name='look_paper', type='2d', builtin='checker',
                                             rgb1='.68 .72 .79', rgb2='.68 .72 .79', mark='cross',
                                             markrgb='.48 .54 .67', width='128', height='128'))
    if tex == 'grid':
        ET.SubElement(asset, 'texture', dict(name='look_grid', type='2d', builtin='checker',
                                             rgb1='.215 .265 .32', rgb2='.225 .275 .33', mark='edge',
                                             markrgb='.32 .39 .46', width='256', height='256'))
    add_mat('look_ground', S['ground'], 'look_' + tex if tex else None,
            {'grid': '4 4', 'paper': '8 8'}.get(tex, '0.42 0.42'))
    if S['backdrop'] == 'cove':
        V, N, T, F = _cove_mesh()
        ET.SubElement(asset, 'mesh', dict(name='look_cove', vertex=_fmt(V), normal=_fmt(N), texcoord=_fmt(T),
                                          face=' '.join(map(str, F.ravel())), inertia='shell'))
        ET.SubElement(world, 'geom', dict(name='look_cove', type='mesh', mesh='look_cove',
                                          material='look_ground', rgba='%s 1' % _fmt(S['ground']['rgb']), **bg))
    else:
        ET.SubElement(world, 'geom', dict(name='look_ground', type='plane', size='40 40 .1',
                                          material='look_ground', rgba='%s 1' % _fmt(S['ground']['rgb']), **bg))
    # Keep the palette complete for paper rendering, including the bare arm.
    add_mat('look_plinth', S['plinth'])
    finishes = _mount_materials(mount, mount_color)
    for part, material in finishes.items():
        add_mat('look_mount_' + part, material)

    def mount_surface(part):
        if part in finishes:
            return 'look_mount_' + part, finishes[part]
        return 'look_' + part, S['plinth'] if part == 'plinth' else S['parts'][part]

    if bottom is not None and mount in MOUNT_HEIGHT:
        z = bottom[0]
        origin = _fmt12([*probe['center_xy'], z])
        for part in mount_parts(mount):
            name = 'look_' + mount + '_' + part
            ET.SubElement(asset, 'mesh', name=name, file=f'mounts/{mount}_{part}.obj')
            mat_name, material = mount_surface(part)
            ET.SubElement(world, 'geom', name=name, type='mesh', mesh=name, pos=origin, material=mat_name,
                          rgba=_fmt(material['rgb']) + ' 1', **vis)
        # The stand can extend below z=0. Move only the visual backdrop.
        if S['backdrop'] == 'plane' and z < MOUNT_HEIGHT[mount]:
            world.find("geom[@name='look_ground']").set('pos', _fmt12([0, 0, z - MOUNT_HEIGHT[mount]]))
    elif bottom is not None:
        z, lo, hi = bottom
        c, r = (lo + hi) / 2, np.linalg.norm((hi - lo) / 2) + 0.01
        top = z - 0.001
        def drum(name, radius, low, high, part, x=0, y=0):
            mat_name, surface = mount_surface(part)
            ET.SubElement(world, 'geom', dict(name='look_' + name, type='cylinder', rgba=_fmt(surface['rgb']) + ' 1',
                pos=_fmt([c[0] + x, c[1] + y, (low + high) / 2]), size=_fmt([radius, (high - low) / 2]),
                material=mat_name, **vis))

        if mount == 'disc' or (style in PLATE_STYLES and top > .05):
            # Plain two-tone mounting plate centred on J1.
            x, y = probe['center_xy'] - c
            drum('edge', .335, top - .042, top - .016, 'base', x, y)
            drum('dial', .335, top - .016, top - .003, 'plinth', x, y)
            drum('seat', .266, top - .003, top, 'base', x, y)
        elif style == 'slate' and top > .12:
            drum('foot', r * 1.18, 0, .034, 'base')
            drum('plinth', r * .72, .034, top - .045, 'plinth')
            drum('band', r * .95, top - .045, top - .035, 'palm')
            drum('plate', r, top - .035, top, 'base')
            for i in range(8):
                angle = math.pi * i / 4
                drum('anchor%d' % i, .012, .034, .042, 'wrist',
                     r * .99 * math.cos(angle), r * .99 * math.sin(angle))
        elif top > 0:
            drum('plinth', r, 0, top, 'plinth')

    # lights: replace the model's
    for parent in root.iter():
        for l in list(parent.findall('light')):
            parent.remove(l)
    ET.SubElement(world, 'light', dict(name='look_env', type='image', texture='look_env',
                                       intensity='%g' % S['env_intensity'], castshadow='false',
                                       diffuse='0 0 0', specular='0 0 0'))
    fill = _light('directional', CAM_AZ + 30, 60, 5, 0, S.get('classic_fill', (.3, .3, .3)), 0.0, shadow=False)
    for i, L in enumerate(S['lights'] + [fill]):     # the last is for the classic renderer only (no intensity)
        a = dict(name='look_%d' % i, type=L['type'], pos=_fmt(L['pos']), dir=_fmt(L['dir']),
                 diffuse=_fmt(L['diffuse']), specular=_fmt([L['specular']] * 3),
                 castshadow='true' if L['shadow'] else 'false', bulbradius='%g' % L['bulb'])
        if L['intensity'] > 0:
            a['intensity'] = '%g' % L['intensity']
        if L['type'] == 'spot':
            a.update(cutoff='%g' % L['cutoff'], softness='%g' % L['softness'], exponent='2', range='20')
        ET.SubElement(world, 'light', a)

    # <visual>: one block (MuJoCo keeps only the last)
    for v in root.findall('visual'):
        root.remove(v)
    visual = ET.Element('visual')
    root.insert(1, visual)
    amb, dif, spec = S['headlight']
    ET.SubElement(visual, 'global', dict(offwidth=str(width), offheight=str(height), fovy='30'))
    if style in PLATE_STYLES or style == 'slate':
        visual.find('global').attrib.update(azimuth='120', elevation='-18')
    ET.SubElement(visual, 'quality', dict(shadowsize='4096' if style in PLATE_STYLES else '8192', offsamples='4' if style in PLATE_STYLES else '8', numslices='64', numstacks='64'))
    ET.SubElement(visual, 'headlight', dict(ambient=_fmt(amb), diffuse=_fmt(dif), specular=_fmt(spec)))
    mp = dict(znear='0.02', zfar='60', shadowclip='3', shadowscale='0.8', haze='0.4')
    rg = {}
    if S['fog']:
        f = S['fog']
        e = probe['extent']                                   # classic fog is in units of the extent
        mp.update(fogstart='%g' % (f['start'] / e), fogend='%g' % (f['end'] / e))
        rg['fog'] = '%s 1' % _fmt(f['color'])
    rg['haze'] = '%s 1' % _fmt(S['clear'])
    ET.SubElement(visual, 'map', mp)
    ET.SubElement(visual, 'rgba', rg)

    # filament render flags
    custom = root.find('custom')
    if custom is None:
        custom = ET.SubElement(root, 'custom')
    flags = dict(S['flags'])
    flags['clear_color'] = tuple(S['clear']) + (1,)
    flags.setdefault('shadows.map_size', 4096)
    flags.setdefault('reflections.enabled', 1)
    flags.setdefault('aa.fxaa', 1)
    if S['fog']:
        f = S['fog']
        flags.update({'fog.enabled': 1, 'fog.color': f['color'], 'fog.distance': f['start'],
                      'fog.density': 0.25, 'fog.maximum_opacity': 1.0, 'fog.height': 3.0, 'fog.height_falloff': 0.3})
    for k, v in flags.items():
        if isinstance(v, str):
            ET.SubElement(custom, 'text', dict(name='filament.' + k, data=v))
        else:
            ET.SubElement(custom, 'numeric', dict(name='filament.' + k, data=_fmt(np.atleast_1d(v))))
    ET.indent(root, '  ')
    return ET.tostring(root, encoding='unicode')
