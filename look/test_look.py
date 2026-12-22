"""The restyled model must be the same physical model: same bodies, joints, tendons,
actuators, collision geoms and options, and bit-identical mj_step results.

    python -m pytest -q look/test_look.py
"""
import os
import sys

import mujoco
import numpy as np
import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
from wam_sim import mjcf          # noqa: E402
from look import style            # noqa: E402

FIELDS = ['body_parentid', 'body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_pos', 'body_quat',
          'body_subtreemass', 'body_gravcomp',
          'jnt_type', 'jnt_bodyid', 'jnt_qposadr', 'jnt_dofadr', 'jnt_axis', 'jnt_pos', 'jnt_range', 'jnt_limited',
          'jnt_stiffness', 'jnt_solref', 'jnt_solimp', 'jnt_margin', 'qpos0', 'qpos_spring',
          'dof_armature', 'dof_damping', 'dof_frictionloss', 'dof_invweight0', 'dof_M0', 'dof_solref', 'dof_solimp',
          'tendon_stiffness', 'tendon_damping', 'tendon_armature', 'tendon_lengthspring', 'tendon_frictionloss',
          'wrap_objid', 'wrap_prm',
          'actuator_trntype', 'actuator_trnid', 'actuator_gear', 'actuator_gainprm', 'actuator_biasprm',
          'actuator_ctrlrange', 'actuator_forcerange']
GEOM = ['geom_type', 'geom_bodyid', 'geom_size', 'geom_pos', 'geom_quat', 'geom_contype', 'geom_conaffinity',
        'geom_condim', 'geom_priority', 'geom_friction', 'geom_solref', 'geom_solimp',
        'geom_margin', 'geom_gap', 'geom_dataid']
OPT = ['timestep', 'gravity', 'integrator', 'cone', 'jacobian', 'solver', 'iterations', 'tolerance',
       'impratio', 'o_margin', 'disableflags', 'enableflags']


def models():
    return [('arm', mjcf.build(meshes=True)), ('elastic', mjcf.build(meshes=True, elastic=True))]


def _orig_geoms(m):
    """Geom ids of the original model's geoms, in a model where look_* geoms were added."""
    return [g for g in range(m.ngeom) if not (m.geom(g).name or '').startswith('look_')]


@pytest.mark.parametrize('name,xml', models())
@pytest.mark.parametrize('sty', sorted(style.STYLES))
def test_same_physics(name, xml, sty):
    a = mujoco.MjModel.from_xml_string(xml)
    b = mujoco.MjModel.from_xml_string(style.restyle(xml, sty))
    for k in ('nq', 'nv', 'nu', 'na', 'nbody', 'njnt', 'ntendon', 'nwrap', 'neq', 'nsite', 'nsensor'):
        assert getattr(a, k) == getattr(b, k), k
    for f in FIELDS:
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)
    for f in OPT:
        np.testing.assert_array_equal(getattr(a.opt, f), getattr(b.opt, f), err_msg='opt.' + f)
    for f in ('meaninertia', 'meanmass', 'meansize'):
        assert getattr(a.stat, f) == getattr(b.stat, f), 'stat.' + f
    # the original geoms, in the same order, with the same collision properties
    gb = _orig_geoms(b)
    assert len(gb) == a.ngeom
    # MuJoCo expresses meshes in principal axes. Welding can rotate these
    # internal frames, so compare the actual surfaces in body coordinates.
    clean = mujoco.MjModel.from_xml_string(style.clean_visuals(xml))
    collision = (a.geom_contype != 0) | (a.geom_conaffinity != 0)
    for f in GEOM:
        np.testing.assert_array_equal(getattr(clean, f), getattr(b, f)[gb], err_msg=f)
        mask = collision if f in ('geom_pos', 'geom_quat', 'geom_size') else slice(None)
        np.testing.assert_array_equal(getattr(a, f)[mask], getattr(b, f)[gb][mask], err_msg=f)
    # the added geoms collide with nothing and sit in the world body
    new = [g for g in range(b.ngeom) if g not in gb]
    assert new and all(b.geom_contype[g] == 0 and b.geom_conaffinity[g] == 0 and b.geom_bodyid[g] == 0 for g in new)

    # bit-identical stepping under a random torque sequence, from a pose off the floor
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    rng = np.random.default_rng(0)
    q0 = np.array([0.3, 0.6, -0.2, 1.4, 0.1, -0.5, 0.2])
    for d in (da, db):
        d.qpos[:7] = q0
    u = rng.normal(0, 4, (400, a.nu))
    for t in range(400):
        da.ctrl[:], db.ctrl[:] = u[t], u[t]
        mujoco.mj_step(a, da)
        mujoco.mj_step(b, db)
        assert da.ncon == db.ncon
    for f in ('qpos', 'qvel', 'qacc', 'qfrc_constraint', 'act'):
        np.testing.assert_array_equal(getattr(da, f), getattr(db, f), err_msg=f)
    assert np.all(np.isfinite(da.qpos))


def test_trajectory_geometry():
    from look import figure
    model, poses = figure.build()
    assert len(poses) == 180
    assert (poses >= model.jnt_range[:, 0]).all() and (poses <= model.jnt_range[:, 1]).all()
    assert np.abs(np.roll(poses, -1, axis=0) - poses).max() < .03
    data = mujoco.MjData(model)
    for i, q in enumerate(poses):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        tool = data.geom('tool')
        tip = tool.xpos + model.geom('tool').size[1] * tool.xmat.reshape(3, 3)[:, 2]
        geom = data.geom(f'look_path{i}')
        dz = model.geom(f'look_path{i}').size[1] * geom.xmat.reshape(3, 3)[:, 2]
        assert min(np.linalg.norm(geom.xpos + sign * dz - tip) for sign in (-1, 1)) < 2e-6
        assert data.ncon == 0


def test_mesh_correspondence():
    from scipy.spatial import cKDTree
    xml = mjcf.build(meshes=True)
    old = mujoco.MjModel.from_xml_string(xml)
    new = mujoco.MjModel.from_xml_string(style.clean_visuals(xml))
    assert old.nmesh == new.nmesh == 9

    def body_vertices(model, g):
        k = model.geom_dataid[g]
        start = model.mesh_vertadr[k]
        points = model.mesh_vert[start:start + model.mesh_vertnum[k]]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[g])
        return points @ rotation.reshape(3, 3).T + model.geom_pos[g]

    for g in np.flatnonzero(old.geom_type == mujoco.mjtGeom.mjGEOM_MESH):
        k = old.geom_dataid[g]
        assert old.mesh(k).name == new.mesh(k).name
        assert new.mesh_normalnum[k] > new.mesh_vertnum[k]
        a, b = body_vertices(old, g), body_vertices(new, g)
        # Include float32 mesh storage and both internal frame transforms.
        assert max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()) < 1e-7
        first = new.mesh_faceadr[k]
        count = new.mesh_facenum[k]
        assert old.mesh_facenum[k] - count == (4 if new.mesh(k).name == 'wrist_yaw_link_fine' else 0)
        f = new.mesh_face[first:first+count]
        edges = np.stack([f, np.roll(f, -1, axis=1)], axis=2).reshape(-1, 2)
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        assert np.all(counts == 2)
        assert len(np.unique(edges, axis=0)) == len(edges)
    assert 'look_tick' not in style.restyle(xml)


def test_iris_default():
    model = mujoco.MjModel.from_xml_string(style.restyle(mjcf.build()))
    for name, rgb in zip(style.SURFACES, style.PALETTES['iris']):
        np.testing.assert_allclose(model.mat('look_' + name).rgba[:3],
                                   np.array(list(bytes.fromhex(rgb)))/255, atol=6e-6)
    assert not any(model.geom(i).name.startswith(('look_tick', 'look_path')) for i in range(model.ngeom))


@pytest.mark.parametrize('arm', ['wam4', 'wam7'])
def test_factory_finishes(arm):
    from wam_sim import view
    scene = view.Scene(arm, palette='factory', mount='barrett')
    m = scene.m
    slots = {}
    for g, _, slot, _ in scene.geoms:
        name = m.geom(g).name or m.mesh(m.geom_dataid[g]).name
        slots[name] = slot
        np.testing.assert_allclose(scene.colors[slot] / 255, m.mat_rgba[m.geom_matid[g], :3], atol=6e-6)
    tube = slots['upper_arm_link_fine']
    cover = slots['shoulder_link_fine']
    assert cover == slots['shoulder_pitch_link_fine']
    elbow = slots['elbow_link_fine']
    assert scene.colors[tube].mean() > scene.colors[cover].mean() > scene.colors[elbow].mean()
    if arm == 'wam4':
        assert slots['forearm_end'] == tube
    else:
        assert slots['forearm_link_fine'] == slots['wrist_pitch_link_fine'] == tube


def test_wam4_forearm():
    """One visual tube reaches the flange. Only the separate tool makes contact."""
    xml = mjcf.build('wam4')
    assert 'forearm_link_fine' not in xml
    m = mujoco.MjModel.from_xml_string(style.restyle(xml))
    tube = m.geom('forearm_end')
    assert tube.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert tube.contype[0] == tube.conaffinity[0] == 0
    assert m.geom('tool').contype[0] == 1
    assert m.mat(tube.matid[0]).name == 'look_shell'
    d = mujoco.MjData(m)
    d.qpos[:] = [.2, .5, -.3, 1.7]
    mujoco.mj_forward(m, d)
    axis = d.site('flange').xmat.reshape(3, 3)[:, 2]
    tip = d.site('flange').xpos
    center = d.geom('forearm_end').xpos
    np.testing.assert_allclose(center + tube.size[1] * axis, tip, atol=1e-10)
    np.testing.assert_allclose(center - tube.size[1] * axis, tip - (.36 - .073) * axis, atol=1e-10)


def test_batch_agrees_with_individual_palettes():
    from look import palettes, paper
    mesh, colors = palettes._batch()
    xml = mjcf.build(meshes=True)
    for name in ('iris', 'factory'):
        m = mujoco.MjModel.from_xml_string(style.restyle(xml, name))
        assert paper.palette_for(m) == name
        individual = palettes.geometry(m)
        row = colors[list(style.PALETTES).index(name)]
        np.testing.assert_array_equal(row[mesh[:, -1].astype(int)], row[individual[:, -1].astype(int)])


@pytest.mark.parametrize('name,xml', models())
def test_default_iris_renderer(name, xml):
    from look import paper, render, replay, replay_live
    model = mujoco.MjModel.from_xml_string(style.restyle(xml))
    assert paper.palette_for(model) == 'iris'
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with render.Renderer(model, 160, 96) as renderer:
        assert renderer.kind == 'paper'
        for camera in (replay.fixed_camera(0), replay_live.camera(0), render.cam()):
            rgb = renderer.render(data, camera)
            assert rgb.shape == (96, 160, 3)
            assert np.any(rgb[:, :, 2].astype(int) - rgb[:, :, 1] > 40)


def test_extra_objects_keep_native_renderer():
    from look import paper
    xml = style.restyle(mjcf.build(meshes=True))
    xml = xml.replace('</worldbody>', '<geom type="sphere" size=".05"/></worldbody>')
    assert paper.palette_for(mujoco.MjModel.from_xml_string(xml)) is None


def test_iris_swingup_white_background(monkeypatch):
    import runpy
    from look import render
    monkeypatch.setenv('WAM_POLE_MOUNT', 'bare')
    balance = runpy.run_path(os.path.join(ROOT, 'examples', 'balance', 'model.py'))
    xml = balance['build'](meshes=True, free_axis=True, marker=0, length=.6, top=.5)
    model = mujoco.MjModel.from_xml_string(style.restyle(xml))
    data = mujoco.MjData(model)
    data.qpos[:7] = [.45, .65, .35, 1.7, -.3, -.7, 0.]
    mujoco.mj_forward(model, data)
    with render.Renderer(model, 480, 270) as renderer:
        assert renderer.kind == 'paper'
        frame = renderer.render(data, render.cam((.30, 0, 1.26), 3.08, 130, -12))
        assert np.all(frame[:, :30] == 255)
        assert np.all(frame[:, -30:] == 255)
        assert np.count_nonzero(frame[:, :, 1] < 200) > 1000
        data.qpos[model.joint('gy').qposadr[0]] += 1.5
        mujoco.mj_forward(model, data)
        moved = renderer.render(data, render.cam((.30, 0, 1.26), 3.08, 130, -12))
        assert np.count_nonzero(np.abs(moved.astype(float)-frame) > 40) > 100
