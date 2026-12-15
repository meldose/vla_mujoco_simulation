# G1 and Go2 simulation scripts

This directory contains separate experiments, rather than a single simulation
application. The G1 tabletop demos include idealized kinematic attachment;
they do not demonstrate a validated physical grasp. Some other scripts publish
Unitree DDS commands and can control hardware; inspect their options and target
before running them.

The MuJoCo scenes and robot meshes are not included in this repository. Most
scripts look for `~/unitree_mujoco/unitree_robots` or `~/unitree_robots`
(relative to this project's location). Set `UNITREE_ROBOTS_DIR` to use another
location. For example,
`g1_table_pick.py` expects `unitree_robots/g1/scene_pick.xml` there. The virtual
camera also accepts an explicit scene path with `--scene`. The exact custom
scene files and their referenced assets must be present; a standard robot model
alone may not contain the objects or cameras required by these demos.

Python dependencies vary by script: MuJoCo and NumPy are needed for simulation,
OpenCV for camera detection, and the Unitree Python SDK and CycloneDDS for DDS
controllers. RealSense capture additionally needs `pyrealsense2` and a camera.
Rendering requires a working MuJoCo graphics backend, including for headless
image capture. Install compatible versions in a virtual environment for your
local setup.

Examples, after installing dependencies and providing the scenes:

```bash
python3 g1_table_pick.py --headless
python3 g1_virtual_camera.py --scene /path/to/scene.xml --headless
python3 g1_vla_lite.py --instruction 'pick up the red block'
python3 g1_vla_client.py --self-test
python3 -m unittest discover -s tests
```

The VLA observation and state scripts produce experimental data, not a
calibrated checkpoint state. The client saves model responses without executing
them; state and action conventions still require independent validation.
