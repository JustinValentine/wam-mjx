# Clean Barrett WAM meshes

These nine visual meshes correspond one-to-one to the supplied Barrett fine STL links. Each OBJ uses metres, the original local frame and the same orientation. Import at unit scale and use the provided corner normals. The CAD assets and these derivatives are covered by the accompanying GPL in COPYING.

The conversion joins coincident seams within 10 nanometres. Across the nine parts it merged 368 redundant vertices. The largest shift measured during welding was 3.84 nanometres. On wrist_yaw_link_fine the conversion removes four overlapping triangles that formed a double-sided sheet across a narrow groove. All other faces are retained. The largest shift refers to matched vertices and excludes this removed sheet.

The normals use corner-angle weighting with a 35-degree crease threshold. These are cleaned triangulations of the supplied models. They retain the original polygon outlines and do not recover analytic CAD surfaces.

Rebuild with `python scripts/clean_meshes.py` in the simulator source tree. The generator uses NumPy and SciPy. Each OBJ header records its source STL hash. Use the original mesh transforms from the matching MuJoCo model when assembling the parts. The plate, cylindrical tool and visual backdrop are separate from the nine CAD files.
