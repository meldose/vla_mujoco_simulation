#!/usr/bin/env python3
"""Experimental Inspire hand contact-grasp controller (fixed-base G1)."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import time

import mujoco
import numpy as np

from simulation_paths import robot_assets


SCENE = robot_assets() / 'g1/inspire/scene_inspire_pick.xml'
ARM = ['left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
       'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    ik = mujoco.MjData(model)
    wrist = model.body('left_wrist_yaw_link').id
    arm = [model.joint(name).id for name in ARM]
    qadr = model.jnt_qposadr[arm]
    dofs = model.jnt_dofadr[arm]
    actuator_ids = [model.actuator(name + '_servo').id for name in ARM]
    fingers = [model.actuator(f'L_{finger}_proximal_joint_servo').id for finger in ('index', 'middle', 'ring', 'pinky')]
    thumb = model.actuator('L_thumb_proximal_pitch_joint_servo').id
    yaw = model.actuator('L_thumb_proximal_yaw_joint_servo').id
    mujoco.mj_forward(model, data)
    start = data.xpos[wrist].copy()
    reference_rotation = data.xmat[wrist].reshape(3, 3).copy()
    # Detect once before moving. Depth is the top surface; the known block is
    # 4 cm tall. This is a fixed offset, not a general grasp-pose estimator.
    # Keep offscreen rendering in a separate process from MuJoCo's viewer.
    # Their OpenGL contexts otherwise may conflict on some desktop drivers.
    camera_env = os.environ.copy()
    camera_env.setdefault('MUJOCO_GL', 'egl')
    if Path('/usr/share/fonts/truetype/dejavu').is_dir():
        camera_env.setdefault('QT_QPA_FONTDIR', '/usr/share/fonts/truetype/dejavu')
    camera_command = [sys.executable, str(Path(__file__).with_name('g1_virtual_camera.py')), '--worker']
    if not args.headless:
        camera_command.append('--show-worker')
    camera = subprocess.Popen(
        camera_command,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=camera_env, start_new_session=True,
    )

    def read_camera():
        try:
            camera.stdin.write(json.dumps({'qpos': data.qpos.tolist()}) + '\n')
            camera.stdin.flush()
            line = camera.stdout.readline()
            if not line:
                raise RuntimeError('Virtual camera process stopped unexpectedly')
            return json.loads(line)
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError('Virtual camera process failed') from exc

    try:
        measurements = read_camera()
        detection = measurements['overhead']
        print(f"Wrist camera: {measurements['wrist']}", flush=True)
    except Exception:
        camera.stdin.close()
        camera.wait()
        raise
    if not detection or 'world_surface_xyz_m' not in detection:
        camera.stdin.close()
        camera.wait()
        raise SystemExit('No red object with valid depth detected; no motion commanded.')
    surface = np.array(detection['world_surface_xyz_m'])
    reach = surface - np.array([.20, 0, .02])
    print(f'Detected surface {surface}; attempted wrist target {reach}', flush=True)
    lift = reach + [0, 0, .15]
    viewer = None
    if not args.headless:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)
    peak = data.body('block').xpos[2]
    block_geom = model.geom('block_geom').id
    contact_fingers = set()
    try:
        for step in range(7000):
            if viewer is not None and not viewer.is_running():
                return
            t = step * model.opt.timestep
            # Refresh the camera target during approach. Ignore detections that
            # jump far from the last position, for example from occlusion.
            if step and step % 200 == 0:
                measurements = read_camera()
                observed = measurements['overhead']
                if t < 3.0 and observed and 'world_surface_xyz_m' in observed:
                    candidate = np.array(observed['world_surface_xyz_m'])
                    if np.linalg.norm(candidate - surface) < .05:
                        surface = candidate
                        reach = surface - np.array([.20, 0, .02])
                        lift = reach + [0, 0, .15]
                if step % 1000 == 0 and t < 3.0:
                    print(f"Camera target: {surface}; wrist camera: {measurements['wrist']}", flush=True)
            hover = reach + np.array([-.02, 0, .13])
            if t < 1.5:
                u = t / 1.5
                target = start + (hover - start) * (u*u*(3-2*u))
            elif t < 3.0:
                u = (t - 1.5) / 1.5
                target = hover + (reach - hover) * (u*u*(3-2*u))
            elif t < 4.5:
                target = reach
            else:
                u = min((t - 4.5) / 2, 1)
                target = reach + (lift - reach) * (u*u*(3-2*u))
            if step % 20 == 0:
                ik.qpos[:] = data.qpos
                for _ in range(12):
                    mujoco.mj_forward(model, ik)
                    jac = np.zeros((3, model.nv))
                    rot_jac = np.zeros((3, model.nv))
                    mujoco.mj_jacBody(model, ik, jac, rot_jac, wrist)
                    rotation = ik.xmat[wrist].reshape(3, 3)
                    orientation_error = .5 * sum(np.cross(rotation[:, k], reference_rotation[:, k]) for k in range(3))
                    j = np.vstack((jac[:, dofs], .25 * rot_jac[:, dofs]))
                    error = np.r_[target - ik.xpos[wrist], .25 * orientation_error]
                    delta = j.T @ np.linalg.solve(j @ j.T + .0025*np.eye(6), error)
                    ik.qpos[qadr] = np.clip(ik.qpos[qadr] + np.clip(delta, -.04, .04), model.jnt_range[arm, 0], model.jnt_range[arm, 1])
                data.ctrl[actuator_ids] = ik.qpos[qadr]
            close = np.clip((t - 3.0) / 1.5, 0, 1)
            data.ctrl[fingers] = close * 1.2
            data.ctrl[thumb] = close * .45
            data.ctrl[yaw] = close * .8
            mujoco.mj_step(model, data)
            if step == 4499:
                contact_fingers.clear()
                for contact in data.contact:
                    if block_geom not in (contact.geom1, contact.geom2):
                        continue
                    other = contact.geom2 if contact.geom1 == block_geom else contact.geom1
                    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[other]) or ''
                    for finger in ('thumb', 'index', 'middle', 'ring', 'pinky'):
                        if body_name.startswith('L_' + finger + '_'):
                            contact_fingers.add(finger)
            if step == 4499 and ('thumb' not in contact_fingers or len(contact_fingers) < 2):
                print(f'Grasp failed: insufficient finger contacts ({sorted(contact_fingers)}); lift cancelled.', flush=True)
                return 1
            if args.headless and step in (2000, 2499, 4000, 6999):
                print(f't={t:.1f} wrist={data.xpos[wrist].round(3)} block={data.body("block").xpos.round(3)} index={data.body("L_index_intermediate").xpos.round(3)} thumb={data.body("L_thumb_distal").xpos.round(3)}', flush=True)
            peak = max(peak, data.body('block').xpos[2])
            if viewer is not None and step % 20 == 0:
                viewer.sync()
                time.sleep(.02)
        final = data.body('block').xpos[2]
        print(f'Block initial height 0.795 m, peak {peak:.3f} m, final {final:.3f} m')
        if final < .85:
            print('Grasp failed: the block was not held above the table.')
            return 1
        print('Block lifted by simulated contacts.')
        return 0
    finally:
        if viewer is not None:
            viewer.close()
        camera.stdin.close()
        try:
            camera.wait(timeout=3)
        except subprocess.TimeoutExpired:
            camera.terminate()
            try:
                camera.wait(timeout=2)
            except subprocess.TimeoutExpired:
                camera.kill()
                camera.wait()
        camera.stdout.close()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Simulation stopped.', file=sys.stderr)
        raise SystemExit(130)
