#!/usr/bin/env python3
"""Capture G1 MuJoCo observations for future UnifoLM-VLA integration.

This produces raw, named simulator data; it does not invent the checkpoint's
state ordering, invoke a model server, or execute robot actions.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from simulation_paths import robot_assets

SCENE = robot_assets() / 'g1/inspire/scene_inspire_pick.xml'
CAMERAS = ('virtual_realsense', 'left_wrist_camera')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/tmp/g1_vla_observation.npz'))
    parser.add_argument('--instruction', default='Pick up the red block')
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    joint_names, joint_positions, joint_velocities = [], [], []
    for i in range(model.njnt):
        if int(model.jnt_type[i]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        joint_names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i))
        joint_positions.append(data.qpos[model.jnt_qposadr[i]])
        joint_velocities.append(data.qvel[model.jnt_dofadr[i]])
    images = {}
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        for camera in CAMERAS:
            renderer.update_scene(data, camera=camera)
            images[camera + '_rgb'] = renderer.render().copy()
    metadata = {'instruction': args.instruction, 'time_s': float(data.time),
                'scene': str(SCENE), 'image_encoding': 'RGB uint8',
                'joint_units': 'radians and radians/second for hinge joints',
                'warning': 'Raw simulation observation, not a validated UnifoLM state vector'}
    np.savez_compressed(args.output, metadata_json=json.dumps(metadata),
                        joint_names=np.asarray(joint_names),
                        joint_positions=np.asarray(joint_positions),
                        joint_velocities=np.asarray(joint_velocities), **images)
    print(f'Saved {len(joint_names)} named joints and {len(images)} RGB images to {args.output}')
    print('Raw capture only: no VLA inference or robot motion was performed.')


if __name__ == '__main__':
    main()
