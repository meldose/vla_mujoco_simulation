#!/usr/bin/env python3
"""Report local readiness for experimental G1 VLA integration."""
from pathlib import Path
import shutil
import subprocess
import numpy as np


def main():
    observation = Path('/tmp/g1_vla_observation.npz')
    state = Path('/tmp/g1_vla_candidate_state.npy')
    if observation.exists():
        try:
            with np.load(observation, allow_pickle=False) as data:
                print(f"Observation: available; {len(data['joint_names'])} joints; cameras {data['virtual_realsense_rgb'].shape} and {data['left_wrist_camera_rgb'].shape}")
        except (ValueError, KeyError, OSError) as exc:
            print(f'Observation: unreadable ({exc})')
    else:
        print('Observation: missing; run g1_vla_observation.py')
    if state.exists():
        try:
            array = np.load(state, allow_pickle=False)
            print(f'Candidate state: available, shape {array.shape}; frame, tool and gripper calibration UNVERIFIED')
        except (ValueError, OSError) as exc:
            print(f'Candidate state: unreadable ({exc})')
    else:
        print('Candidate state: missing; run g1_vla_state.py')
    if shutil.which('nvidia-smi'):
        try:
            proc = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True, timeout=5)
            print('NVIDIA GPU:', proc.stdout.strip() if proc.returncode == 0 else 'not available to nvidia-smi')
        except (OSError, subprocess.TimeoutExpired):
            print('NVIDIA GPU: check failed')
    else:
        print('NVIDIA GPU: nvidia-smi not found')
    print('Inference server / checkpoint: not verified by this check')
    print('Action mapping and physical grasp: not validated; execution disabled')


if __name__ == '__main__':
    main()
