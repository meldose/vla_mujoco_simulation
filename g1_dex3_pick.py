#!/usr/bin/env python3
"""G1 Dex3 tabletop pick-and-place: kinematic motion with idealized attachment.

Uses the Unitree ROS G1 model with seven joints per hand. An overhead RGB-D
camera detects the object; the grasp is assisted, not a physical contact grasp.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

DEFAULT_MODEL = Path.home() / 'rosbags/unitree_ros/robots/g1_description/g1_29dof_with_hand_rev_1_0.xml'
OBJECTS = {'block': ('box', '.02 .02 .02', '.9 .03 .02 1', .20, .04),
           'can': ('cylinder', '.017 .02', '.15 .6 .9 1', .25, .09),
           'ball': ('sphere', '.02', '.95 .8 .15 1', .30, .14)}
ARM = [f'left_{part}_joint' for part in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
FINGERS = [f'left_hand_{part}_joint' for part in ('thumb_0', 'thumb_1', 'thumb_2', 'middle_0', 'middle_1', 'index_0', 'index_1')]
CLOSED = np.array([.3, .65, .8, -.8, -.7, -.8, -.7])
# Approximate wrist-to-object offset, tuned for the Dex3 model's geometry.
OFFSET = np.array([.12, .00, -.04])
OFFSETS = {'block': np.array([.12, -.01, -.04]),
           'can': np.array([.14, -.01, -.06])}
FINGER_GROUPS = {'thumb': (0, 1, 2), 'middle': (3, 4), 'index': (5, 6)}


def finger_gaps(model, data, object_geom, finger_geoms):
    """Minimum signed object-to-finger distance; negative means overlap."""
    return {name: min(mujoco.mj_geomDistance(model, data, object_geom, geom, .5, None)
                      for geom in geoms) for name, geoms in finger_geoms.items()}


def make_model(path):
    if not path.is_file():
        raise FileNotFoundError(f'G1 hand model not found: {path}; provide --model pointing to a compatible MJCF')
    root = ET.parse(path).getroot()
    compiler = root.find('compiler')
    compiler.set('meshdir', str((path.parent / compiler.get('meshdir', '')).resolve()))
    wrist_body = root.find(".//body[@name='left_wrist_yaw_link']")
    if wrist_body is None:
        raise ValueError('Model has no left_wrist_yaw_link for the wrist camera')
    ET.SubElement(wrist_body, 'camera', name='dex3_wrist_camera', pos='.05 -.085 .10',
                  xyaxes='0 -1 0 .4 0 .9165', fovy='70')
    world = root.find('worldbody')
    # Avoid washing out object colors with the model's default headlights.
    for light in root.findall('.//light'):
        light.set('diffuse', '.4 .4 .4')
        light.set('specular', '0 0 0')
    for headlight in root.findall('./visual/headlight'):
        headlight.set('diffuse', '.3 .3 .3')
        headlight.set('specular', '0 0 0')
    ET.SubElement(world, 'camera', name='virtual_realsense', pos='.34 .20 1.50', fovy='55')
    ET.SubElement(world, 'geom', name='demo_floor', type='plane', size='3 3 .1', rgba='.35 .4 .45 1')
    ET.SubElement(world, 'geom', name='demo_table', type='box', pos='.60 .12 .745', size='.35 .45 .03', rgba='.48 .3 .17 1')
    for name, (shape, size, rgba, y, _) in OBJECTS.items():
        body = ET.SubElement(world, 'body', name='demo_' + name, pos=f'.34 {y} .795')
        ET.SubElement(body, 'freejoint')
        ET.SubElement(body, 'geom', type=shape, size=size, mass='.1', rgba=rgba)
    ET.SubElement(root, 'statistic', center='.25 0 .7', extent='1.5')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', azimuth='-120', elevation='-18')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def camera_worker(model_path, color, show):
    """Detect the object and optionally show both cameras in a separate process."""
    import cv2
    from g1_virtual_camera import detect_world, WIDTH, HEIGHT

    model = make_model(model_path)
    data = mujoco.MjData(model)
    window = None
    if show:
        import tkinter as tk
        window = tk.Tk()
        window.title('Dex3 overhead and left wrist cameras')
        overhead_label = tk.Label(window)
        overhead_label.pack(side=tk.LEFT)
        wrist_label = tk.Label(window)
        wrist_label.pack(side=tk.RIGHT)
        window.protocol('WM_DELETE_WINDOW', window.withdraw)
    try:
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            for line in sys.stdin:
                data.qpos[:] = json.loads(line)
                mujoco.mj_forward(model, data)
                result, overhead = detect_world(model, data, renderer, color, 'virtual_realsense')
                if show:
                    _, wrist = detect_world(model, data, renderer, color, 'dex3_wrist_camera')
                    if result:
                        x, y, w, h = result['bbox']
                        cv2.rectangle(overhead, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    for label, frame in ((overhead_label, overhead), (wrist_label, wrist)):
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        photo = tk.PhotoImage(data=f'P6 {WIDTH} {HEIGHT} 255\n'.encode() + rgb.tobytes(), format='PPM')
                        label.configure(image=photo)
                        label.image = photo
                    window.update_idletasks()
                    window.update()
                print(json.dumps(result), flush=True)
    finally:
        if window is not None:
            window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL, help='G1 MJCF with Dex3 hands and adjacent meshes')
    parser.add_argument('--object', choices=OBJECTS, default='can')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--speed', type=float, default=4.0,
                        help='animation speed multiplier, 0.25 to 4 (default: 4)')
    parser.add_argument('--view', choices=('side', 'default'), default='side',
                        help='initial viewer angle (default: side)')
    parser.add_argument('--no-wrist-camera', action='store_true', help='disable the separate wrist camera window')
    parser.add_argument('--save-wrist-frame', type=Path, help='save a wrist camera image at pickup (PNG)')
    parser.add_argument('--camera-worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--show-camera-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.camera_worker:
        camera_worker(args.model.expanduser().resolve(), {'block': 'red', 'can': 'blue', 'ball': 'yellow'}[args.object], args.show_camera_worker)
        return
    if args.save_wrist_frame and not args.headless:
        parser.error('--save-wrist-frame requires --headless')
    if not np.isfinite(args.speed) or not .25 <= args.speed <= 4:
        parser.error('--speed must be between 0.25 and 4')
    offset = OFFSETS.get(args.object, OFFSET)
    model = make_model(args.model.expanduser().resolve())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    wrist = model.body('left_wrist_yaw_link').id
    body = model.body('demo_' + args.object).id
    object_qpos = model.jnt_qposadr[model.body_jntadr[body]]
    joints = np.array([model.joint(name).id for name in ARM])
    qadr, dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    fingers = np.array([model.jnt_qposadr[model.joint(name).id] for name in FINGERS])
    object_geom = model.body_geomadr[body]
    finger_geoms = {}
    for name in FINGER_GROUPS:
        finger_geoms[name] = [geom for geom in range(model.ngeom)
                              if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                                   model.geom_bodyid[geom]) or '').startswith('left_hand_' + name)
                              and model.geom_contype[geom]]
        if not finger_geoms[name]:
            raise RuntimeError(f'No collision geometry found for {name}')
    finger_pose = np.zeros(len(FINGERS))
    closed_pose = None
    pickup = None
    destination = np.array([.34, OBJECTS[args.object][4], .795])
    up = np.array([0., 0., .18])
    viewer = None
    env = os.environ.copy()
    env.setdefault('MUJOCO_GL', 'egl')
    command = [sys.executable, str(Path(__file__).resolve()), '--camera-worker', '--object', args.object,
               '--model', str(args.model.expanduser().resolve())]
    if not args.headless and not args.no_wrist_camera:
        command.append('--show-camera-worker')
    camera = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    if not args.headless:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)
        if args.view == 'side':
            viewer.cam.lookat[:] = (.28, .18, .85)
            viewer.cam.distance = 1.65
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -8
    attachment = None
    try:
        def observe():
            try:
                camera.stdin.write(json.dumps(data.qpos.tolist()) + '\n')
                camera.stdin.flush()
                line = camera.stdout.readline()
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError('Camera process stopped unexpectedly') from exc
            if not line:
                raise RuntimeError('Camera process stopped unexpectedly')
            return json.loads(line)

        observation = observe()
        if not observation or 'world_surface_xyz_m' not in observation:
            raise RuntimeError('Object not detected with valid depth; pickup cancelled')
        surface = np.array(observation['world_surface_xyz_m'])
        if not (.30 <= surface[0] <= .39 and .15 <= surface[1] <= .32 and abs(surface[2] - .815) < .02):
            raise RuntimeError(f'Detection outside tabletop pickup area: {surface}')
        print(f'Camera detected {args.object} surface at {surface} m', flush=True)
        last_observation = surface.copy()
        reference_area = float(observation['area_px'])
        last_seen = 0
        pickup = np.array([surface[0], surface[1], .795]) - offset
        phases = [('approach', pickup + up, 150), ('descend', pickup, 110), ('close', pickup, 60),
                  ('lift', pickup + up, 110), ('transfer', destination - offset + up, 110),
                  ('lower', destination - offset, 110), ('open', destination - offset, 60),
                  ('withdraw', destination - offset + up, 110)]
        # Keep the camera sampling cadence in rendered frames; faster motion
        # uses fewer frames and therefore fewer expensive renders.
        camera_interval = 10
        detection_timeout = max(camera_interval, round(100 / args.speed))
        for phase, end, steps in phases:
            steps = max(2, round(steps / args.speed))
            begin = data.xpos[wrist].copy()
            if phase in ('descend', 'close', 'lift'):
                end = pickup + (up if phase == 'lift' else 0)
            if phase == 'descend':
                print('Using last reliable camera position during descent.', flush=True)
            if phase == 'lift':
                if args.save_wrist_frame:
                    import cv2
                    with mujoco.Renderer(model, height=360, width=480) as renderer:
                        renderer.update_scene(data, camera='dex3_wrist_camera')
                        frame = renderer.render()
                        if not cv2.imwrite(str(args.save_wrist_frame), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
                            raise RuntimeError(f'Could not save image: {args.save_wrist_frame}')
                    print(f'Saved wrist image to {args.save_wrist_frame}', flush=True)
                gaps = finger_gaps(model, data, object_geom, finger_geoms)
                print('Finger gaps (mm):', {name: round(gap * 1000, 1) for name, gap in gaps.items()}, flush=True)
                # The can pose is tuned for a three-finger enclosure. Refuse
                # the assisted attachment if it is visibly misaligned or any
                # finger intersects the object at the start of the lift.
                if args.object == 'can' and any(gap < 0 or gap > .003 for gap in gaps.values()):
                    raise RuntimeError('Blue can grasp is not aligned within 3 mm at every finger; pickup cancelled')
                closed_pose = finger_pose.copy()
                attachment = data.xpos[body].copy() - data.xpos[wrist]
                alignment = np.linalg.norm(attachment - offset)
                print(f'Wrist alignment error: {alignment * 1000:.1f} mm (simulator reference)', flush=True)
                if alignment > (.005 if args.object == 'can' else .01):
                    raise RuntimeError('Wrist did not reach the grasp target')
            if phase in ('transfer', 'lower', 'open', 'withdraw'):
                end = destination - attachment + (up if phase in ('transfer', 'withdraw') else 0)
            for i in range(steps):
                if viewer is not None and not viewer.is_running():
                    return
                if i % camera_interval == 0:
                    observation = observe()
                    if phase == 'approach':
                        if observation and 'world_surface_xyz_m' in observation:
                            candidate = np.array(observation['world_surface_xyz_m'])
                            if (float(observation['area_px']) / reference_area >= .8
                                    and np.linalg.norm(candidate - last_observation) <= .004):
                                last_observation = candidate
                                last_seen = i
                        if i - last_seen > detection_timeout:
                            raise RuntimeError('Object detection lost during approach; pickup cancelled')
                        pickup = np.array([*last_observation[:2], .795]) - offset
                        end = pickup + up
                u = i / (steps - 1)
                u = u * u * (3 - 2 * u)
                target = begin * (1 - u) + end * u
                for _ in range(10):
                    mujoco.mj_forward(model, data)
                    jac = np.zeros((3, model.nv))
                    mujoco.mj_jacBody(model, data, jac, None, wrist)
                    j = jac[:, dofs]
                    delta = j.T @ np.linalg.solve(j @ j.T + .0025 * np.eye(3), target - data.xpos[wrist])
                    data.qpos[qadr] = np.clip(data.qpos[qadr] + np.clip(delta, -.04, .04), model.jnt_range[joints, 0], model.jnt_range[joints, 1])
                if phase == 'close':
                    # Move each finger independently, stopping before its
                    # collision geometry penetrates the selected object.
                    for name, indices in FINGER_GROUPS.items():
                        indices = list(indices)
                        previous = finger_pose[indices].copy()
                        finger_pose[indices] = CLOSED[indices] * u
                        data.qpos[fingers] = finger_pose
                        mujoco.mj_forward(model, data)
                        if finger_gaps(model, data, object_geom, {name: finger_geoms[name]})[name] < .0005:
                            # Refine the safe point between the previous and
                            # proposed poses instead of stopping a full frame early.
                            proposed = finger_pose[indices].copy()
                            safe, blocked = 0.0, 1.0
                            for _ in range(8):
                                fraction = (safe + blocked) / 2
                                finger_pose[indices] = previous + fraction * (proposed - previous)
                                data.qpos[fingers] = finger_pose
                                mujoco.mj_forward(model, data)
                                gap = finger_gaps(model, data, object_geom, {name: finger_geoms[name]})[name]
                                if gap >= .0005:
                                    safe = fraction
                                else:
                                    blocked = fraction
                            finger_pose[indices] = previous + safe * (proposed - previous)
                elif phase == 'open':
                    finger_pose = closed_pose * (1 - u)
                data.qpos[fingers] = finger_pose
                mujoco.mj_forward(model, data)
                if phase in ('lift', 'transfer', 'lower'):
                    data.qpos[object_qpos:object_qpos+3] = data.xpos[wrist] + attachment
                    mujoco.mj_forward(model, data)
                if viewer is not None:
                    viewer.sync()
                    time.sleep(.02)
            error = np.linalg.norm(data.xpos[wrist] - end)
            if error > .025:
                raise RuntimeError(f'{phase}: wrist position error {error:.3f} m')
            print(f'{args.object}: {phase}', flush=True)
        error = np.linalg.norm(data.xpos[body] - destination)
        print(f'Placement error: {error * 1000:.1f} mm; idealized attachment, not a physical grasp.')
        if error > .015:
            raise RuntimeError('Placement error exceeds 15 mm')
        while viewer is not None and viewer.is_running():
            viewer.sync()
            time.sleep(.02)
    finally:
        if viewer is not None:
            viewer.close()
        if camera is not None:
            try:
                camera.stdin.close()
            except BrokenPipeError:
                pass
            try:
                camera.wait(timeout=3)
            except subprocess.TimeoutExpired:
                camera.terminate()
                camera.wait()
            camera.stdout.close()


if __name__ == '__main__':
    main()
