#!/usr/bin/env python3
"""Live camera-guided G1 Inspire visualization with an idealized attachment.

This kinematic demonstration uses repeated camera frames during the approach.
It is not a dynamic physical grasp and does not use a VLA model.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import mujoco
import numpy as np

from simulation_paths import robot_assets

HERE = Path(__file__).resolve().parent
SCENE = robot_assets() / 'g1/inspire/scene_inspire_assisted.xml'
OBJECTS = {'block': ('red', (.34, .04)), 'can': ('blue', (.34, .09)), 'ball': ('yellow', (.34, .14))}
ARM = [f'left_{part}_joint' for part in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
OFFSET = np.array([.16, .02, -.04])
HEIGHT = .795


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--object', choices=OBJECTS, default='can', help='object to pick (default: blue can)')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--debug-contact', action='store_true', help='print simulated geometry gaps at pickup')
    parser.add_argument('--report', type=Path, help='save simulation measurements as JSON')
    parser.add_argument('--hold-seconds', type=float, default=3.0, help='nominal animation seconds to hold object aloft (default: 3)')
    args = parser.parse_args()
    if not 0 <= args.hold_seconds <= 60:
        parser.error('--hold-seconds must be between 0 and 60')
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    wrist = model.body('left_wrist_yaw_link').id
    body = model.body(args.object).id
    block_qpos = model.jnt_qposadr[model.body_jntadr[body]]
    joints = np.array([model.joint(name).id for name in ARM])
    qadr, dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    fingers = [f'L_{finger}_{part}_joint' for finger in ('index', 'middle', 'ring', 'pinky') for part in ('proximal', 'intermediate')]
    fingers += ['L_thumb_proximal_yaw_joint', 'L_thumb_proximal_pitch_joint', 'L_thumb_intermediate_joint', 'L_thumb_distal_joint']
    finger_qadr = [model.jnt_qposadr[model.joint(name).id] for name in fingers]
    closed = np.array([.64]*8 + [.64,.28,.448,.672])
    color, destination = OBJECTS[args.object]
    env = os.environ.copy()
    env.setdefault('MUJOCO_GL', 'egl')
    command = [sys.executable, str(HERE / 'g1_virtual_camera.py'), '--worker', '--scene', str(SCENE), '--color', color]
    if not args.headless:
        command.append('--show-worker')
    camera = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, env=env, start_new_session=True)
    viewer = None
    try:
        def observe():
            camera.stdin.write(json.dumps({'qpos': data.qpos.tolist()}) + '\n')
            camera.stdin.flush()
            line = camera.stdout.readline()
            if not line:
                raise RuntimeError('Camera process stopped unexpectedly')
            return json.loads(line).get('overhead')

        obs = observe()
        if not obs or 'world_surface_xyz_m' not in obs:
            raise RuntimeError(f'{color} object not detected; no movement started')
        surface = np.array(obs['world_surface_xyz_m'])
        if not (.30 <= surface[0] <= .39 and .15 <= surface[1] <= .32 and abs(surface[2] - .815) < .02):
            raise RuntimeError(f'Detection outside tabletop pickup area: {surface}')
        initial_xy_error = float(np.linalg.norm(surface[:2] - data.xpos[body][:2]))
        detection_errors = [initial_xy_error]
        hold_max_drift = 0.0
        accepted_updates = 1
        rejected_updates = 0
        print(f'Camera: {args.object} surface {surface}; initial XY error {initial_xy_error*1000:.1f} mm (simulator reference); assisted grasp enabled', flush=True)
        if not args.headless:
            from mujoco import viewer as mj_viewer
            viewer = mj_viewer.launch_passive(model, data)
        start = data.xpos[wrist].copy()
        up = np.array([0., 0., .18])
        offset = None
        local_offset = None
        local_object_rotation = None
        last_observation = surface.copy()
        reference_area = float(obs['area_px'])
        last_seen = 0
        total_frames = 0
        # Smooth trajectories are replanned from fresh vision measurements
        # during the approach, then the last measurement is frozen at pickup.
        phases = [('approach', 150), ('descend', 110), ('close', 50), ('lift', 110)]
        if args.hold_seconds > 0:
            phases.append(('hold', max(2, round(args.hold_seconds / .02))))
        phases += [('transfer', 110), ('lower', 110), ('withdraw', 110)]
        for phase, frames in phases:
            phase_start = data.xpos[wrist].copy()
            if phase == 'descend':
                # The hand can hide the stationary object during descent.
                # Use the last reliable approach measurement for this
                # idealized simulation instead of tracking a partial blob.
                print('Using last reliable camera position during descent (object may be occluded).', flush=True)
            if phase == 'hold':
                hold_position = data.xpos[body].copy()
                if hold_position[2] < HEIGHT + .10:
                    raise RuntimeError('Object was not lifted high enough to hold')
            if phase == 'lift':
                if args.debug_contact:
                    obj_geom = model.body_geomadr[body]
                    gaps = {}
                    for geom in range(model.ngeom):
                        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom]) or ''
                        if body_name.startswith(('L_thumb_', 'L_index_', 'L_middle_', 'L_ring_', 'L_pinky_')) and model.geom_contype[geom]:
                            finger = body_name.split('_')[1]
                            segment = np.zeros(6)
                            distance = mujoco.mj_geomDistance(model, data, obj_geom, geom, .5, segment)
                            if finger not in gaps or distance < gaps[finger][0]:
                                gaps[finger] = (distance, segment.copy())
                    print('Pickup geometry gaps in mm:', {k: round(v[0]*1000, 1) for k,v in gaps.items()}, flush=True)
                    print('Closest points:', {k: v[1].round(3).tolist() for k,v in gaps.items()}, 'object',data.xpos[body].round(3), 'wrist',data.xpos[wrist].round(3), flush=True)
                offset = data.xpos[body].copy() - data.xpos[wrist]
                alignment_error = float(np.linalg.norm(offset - OFFSET))
                print(f'Grasp alignment error: {alignment_error * 1000:.1f} mm (simulator reference)', flush=True)
                wrist_rotation = data.xmat[wrist].reshape(3, 3).copy()
                local_offset = wrist_rotation.T @ offset
                local_object_rotation = wrist_rotation.T @ data.xmat[body].reshape(3, 3)
                if alignment_error > .010:
                    raise RuntimeError('Hand is too far from the detected object; pickup cancelled')
            for i in range(frames):
                frame_start = time.monotonic()
                if viewer is not None and not viewer.is_running():
                    return 0
                if total_frames % 10 == 0:
                    obs = observe()
                    if obs and 'world_surface_xyz_m' in obs and phase == 'approach':
                        candidate = np.array(obs['world_surface_xyz_m'])
                        # A shrinking color blob can mean the hand is covering
                        # the object; its visible centroid is then biased.
                        area_ratio = float(obs.get('area_px', 0)) / reference_area
                        jump = np.linalg.norm(candidate - last_observation)
                        if area_ratio >= .8 and jump <= .004:
                            last_observation = candidate
                            last_seen = total_frames
                            accepted_updates += 1
                            detection_errors.append(float(np.linalg.norm(candidate[:2] - data.xpos[body][:2])))
                        else:
                            rejected_updates += 1
                    if phase == 'approach' and total_frames - last_seen > 100:
                        raise RuntimeError('Object detection lost during approach; pickup cancelled')
                pick = np.array([*last_observation[:2], HEIGHT]) - OFFSET
                wrist_rotation = data.xmat[wrist].reshape(3, 3)
                current_offset = wrist_rotation @ local_offset if local_offset is not None else OFFSET
                place = np.array([*destination, HEIGHT]) - current_offset
                ends = {'approach': pick + up, 'descend': pick, 'close': pick, 'lift': pick + up,
                        'hold': phase_start, 'transfer': place + up, 'lower': place, 'withdraw': place + up}
                u = i / (frames - 1)
                smooth = u*u*(3-2*u)
                target = phase_start * (1-smooth) + ends[phase] * smooth
                for _ in range(10):
                    mujoco.mj_forward(model, data)
                    jac = np.zeros((3, model.nv))
                    mujoco.mj_jacBody(model, data, jac, None, wrist)
                    j = jac[:, dofs]
                    delta = j.T @ np.linalg.solve(j @ j.T + .0025*np.eye(3), target-data.xpos[wrist])
                    data.qpos[qadr] = np.clip(data.qpos[qadr] + np.clip(delta, -.04, .04), model.jnt_range[joints, 0], model.jnt_range[joints, 1])
                closure = .8*smooth if phase == 'close' else (.8 if phase in ('lift','hold','transfer','lower') else (.8*(1-smooth) if phase == 'withdraw' else 0))
                data.qpos[finger_qadr] = closure * closed
                mujoco.mj_forward(model, data)
                if phase in ('lift', 'hold', 'transfer', 'lower'):
                    wrist_rotation = data.xmat[wrist].reshape(3, 3)
                    data.qpos[block_qpos:block_qpos+3] = data.xpos[wrist] + wrist_rotation @ local_offset
                    object_rotation = np.ascontiguousarray(wrist_rotation @ local_object_rotation)
                    mujoco.mju_mat2Quat(data.qpos[block_qpos+3:block_qpos+7], object_rotation.ravel())
                    mujoco.mj_forward(model, data)
                if phase == 'hold':
                    hold_max_drift = max(hold_max_drift, float(np.linalg.norm(data.xpos[body] - hold_position)))
                if viewer is not None:
                    viewer.sync()
                    time.sleep(max(0, .02 - (time.monotonic()-frame_start)))
                total_frames += 1
            if phase == 'hold':
                drift = hold_max_drift
                print(f'{args.object}: held for {args.hold_seconds:.1f} nominal animation seconds; drift {drift * 1000:.2f} mm', flush=True)
                if drift > .002:
                    raise RuntimeError('Object drift exceeded 2 mm during hold')
            else:
                print(f'{args.object}: {phase}', flush=True)
        error = np.linalg.norm(data.xpos[body] - np.array([*destination, HEIGHT]))
        print(f'Placement error: {error*1000:.1f} mm (idealized attachment, not physical grasp).')
        print(f'Camera updates accepted: {accepted_updates}; rejected low-quality updates: {rejected_updates}; max XY error against simulator: {max(detection_errors)*1000:.1f} mm')
        if args.report:
            report = {'object': args.object, 'grasp': 'idealized_attachment',
                      'camera_reference': 'MuJoCo ground truth; XY surface-to-object-center comparison',
                      'initial_camera_xy_error_m': initial_xy_error,
                      'max_camera_xy_error_m': max(detection_errors),
                      'grasp_alignment_error_m': alignment_error,
                      'accepted_camera_updates': accepted_updates, 'rejected_low_quality_updates': rejected_updates,
                      'hold_nominal_seconds': args.hold_seconds, 'max_hold_drift_m': hold_max_drift,
                      'placement_error_m': float(error)}
            args.report.write_text(json.dumps(report, indent=2) + '\n')
            print(f'Saved measurements to {args.report}')
        if error > .015:
            raise RuntimeError('Placement error exceeds 15 mm')
        if viewer is not None:
            while viewer.is_running():
                viewer.sync()
                time.sleep(.02)
        return 0
    finally:
        if viewer is not None:
            viewer.close()
        camera.stdin.close()
        try:
            camera.wait(timeout=3)
        except subprocess.TimeoutExpired:
            camera.terminate()
            camera.wait(timeout=2)
        camera.stdout.close()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
