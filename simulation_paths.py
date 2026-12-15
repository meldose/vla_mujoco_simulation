"""Locate the external Unitree MuJoCo robot assets."""
import os
from pathlib import Path


def robot_assets():
    """Return the configured or first existing unitree_robots directory."""
    configured = os.environ.get('UNITREE_ROBOTS_DIR')
    if configured:
        return Path(configured).expanduser()
    home = Path(__file__).resolve().parents[2]
    candidates = (home / 'unitree_mujoco' / 'unitree_robots', home / 'unitree_robots')
    return next((path for path in candidates if path.is_dir()), candidates[0])
