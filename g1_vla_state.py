#!/usr/bin/env python3
"""Create an experimental 23-value G1 VLA state from a saved simulation snapshot.

The state layout follows Unitree's data converter. Wrist body origins are used
as approximate end-effector frames; their correspondence to the dataset's tool
frames and gripper semantics is unverified. Never treat output as calibrated.
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from simulation_paths import robot_assets

SCENE = robot_assets() / 'g1/inspire/scene_inspire_pick.xml'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation', type=Path, default=Path('/tmp/g1_vla_observation.npz'))
    parser.add_argument('--output', type=Path, default=Path('/tmp/g1_vla_candidate_state.npy'))
    parser.add_argument('--frame', choices=('world', 'base'), required=True,
                        help='candidate reference frame; dataset convention is unverified')
    parser.add_argument('--left-gripper', type=float, required=True, help='experimental left scalar, dataset calibration required')
    parser.add_argument('--right-gripper', type=float, required=True, help='experimental right scalar, dataset calibration required')
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    with np.load(args.observation, allow_pickle=False) as archive:
        names, positions = archive['joint_names'], archive['joint_positions']
    if len(names) != len(positions) or not np.isfinite(positions).all():
        parser.error('Invalid joint names or positions in observation')
    for name, value in zip(names, positions):
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
        if joint < 0:
            parser.error(f'Unknown joint in snapshot: {name}')
        data.qpos[model.jnt_qposadr[joint]] = value
    mujoco.mj_forward(model, data)
    base = model.body('g1_fixed_base').id
    origin = np.zeros(3) if args.frame == 'world' else data.xpos[base]
    basis = np.eye(3) if args.frame == 'world' else data.xmat[base].reshape(3, 3)
    parts = []
    for side in ('left', 'right'):
        wrist = model.body(f'{side}_wrist_yaw_link').id
        position = basis.T @ (data.xpos[wrist] - origin)
        rotation = basis.T @ data.xmat[wrist].reshape(3, 3)
        # Unitree's 6D rotation representation concatenates the first two columns.
        parts.extend((position, rotation[:, 0], rotation[:, 1]))
    waist = [data.joint(name).qpos[0] for name in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')]
    # Unitree conversion code orders the two scalars right then left.
    state = np.concatenate((*parts, [args.right_gripper, args.left_gripper], waist)).astype(np.float32)
    if state.shape != (23,) or not np.isfinite(state).all():
        raise RuntimeError('Invalid generated state')
    np.save(args.output, state)
    print(f'Saved experimental candidate state {state.shape} to {args.output}')
    print(f'Frame={args.frame}; wrist origins used as tool frames; gripper values are user supplied.')
    print('Not validated for inference or action execution.')


if __name__ == '__main__':
    main()
