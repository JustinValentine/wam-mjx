# WAM figures

The default Iris scene uses violet links, lilac joints and a gold wrist accent. The thin mounting plate is centred on the first joint and has no collision geometry. Select `--style slate` for the earlier teal version.

The styled viewer uses cleaned OBJs from the bundled meshes’ `clean/` directory. Run `python scripts/clean_meshes.py` from the project root to rebuild them. The original STLs remain available in `--style plain`. Welding joins seams within 10 nm, and the wrist yaw mesh loses four overlapping triangles. Angle-weighted normals preserve creases at 35 degrees.

## Mesh illustrations

Run `python -m look.palettes` to render four 2400 × 1800 orthographic views of the cleaned arm and a labeled comparison under `look/out/palettes/`. The offline renderer uses a C++20 compiler, the mesh corner normals supplied by MuJoCo, ambient occlusion and a soft area light. Use `--preview` for smaller test renders.

For the live viewer run `mjpython scripts/view.py slax` on macOS or `python scripts/view.py slax` on Linux. Choose `jade`, `vermilion`, `iris` or `porcelain`. The live renderer shares the material colors and uses its own lighting. Use `--style research` for the earlier cobalt and orange palette.

## Recorded motion

Run `python -m look.replay /path/to/freedrive_20261207_202755.csv` for the 18-second Iris video. It uses the recorded SLAX joint angles from 332.5 s through 350.5 s, linearly interpolated at 30 frames/s. MuJoCo computes the forward kinematics for each frame. The offline renderer uses the same cleaned meshes, mounting plate, and palette as the paper illustrations. The camera is fixed and orthographic. The input CSV has a comment, a header, then time in seconds and q1 through q7 in radians. No hardware connection is involved.

Run `python -m look.replay_live /path/to/freedrive_20261207_202755.csv` for a second view with a gently moving camera. This uses the same time window, paper renderer, lighting and Iris materials at 1920 × 1080, 60 frames/s. Add `--preview` for a framing check.

## Optional motion example

Run `python -m look.figure` from the project root to generate two 2400 × 1800 PNGs and a six-second clip in `look/out`. Use `iris.png` for the clean view or `trajectory.png` and `trajectory.mp4` for the tool path. These figures place a drawing plane against the bottom of the plate. The interactive scene retains the full space below the arm.

The coloured curve joins 180 forward-kinematic tool-tip positions along a prescribed figure eight. Purple to orange indicates progression through a cycle. Dots mark half-second intervals at 30 frames per second. The example uses inverse kinematics and demonstrates geometry only. It provides no measurements of tracking or controller accuracy.

- `style.py`: `restyle(xml, 'iris' | 'research' | 'slate' | 'studio' | 'dark' | 'lab')` takes the MJCF from `mjcf.build` (or a task built on it) and returns it with materials, lights, a backdrop and a mount. The floor geom keeps its collision settings but is hidden.
- `render.py`: `Renderer(model, w, h)` renders frames. `clip(model, qpos, path, camera)` writes an MP4 or GIF.
- `make_media.py`: makes everything in `out/`.

For the clean WAM with a paper palette, stills and clips default to the orthographic C++20 renderer used by both replays. The force-sensor swing-up uses the same renderer with a pure white background. Scenes with unsupported objects or other styles use MuJoCo Filament so the full scene remains visible. Pass `renderer='filament'` or `renderer='classic'` for native perspective views. The interactive viewer approximates the Iris lighting and shadows.

```python
import mujoco
from wam_sim import mjcf
from look import style, render

m = mujoco.MjModel.from_xml_string(style.restyle(mjcf.build(meshes=True)))
d = mujoco.MjData(m)
d.qpos[:7] = [0.45, 0.65, 0.35, 1.7, -0.3, -0.7, 0.0]
mujoco.mj_forward(m, d)
with render.Renderer(m, 1920, 1080, ss=2) as r:      # ss=2: 2x supersampling
    render.save(r.render(d, render.cam((.20, .125, 1.025), 2.45, 133, -20)), 'wam.png')
```

To film a running sim, keep one `Renderer` and call `r.render(d, cam)` every 1/30 s of sim time. Then pass the frames to `render.write(frames, 'out.mp4')`.

```
python look/make_media.py
python -m pytest -q look/test_look.py
```
