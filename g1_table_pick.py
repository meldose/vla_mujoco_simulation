#!/usr/bin/env python3
"""Kinematic G1 tabletop pick-and-place with an idealized block attachment."""
import argparse
from pathlib import Path
import time

import mujoco
import numpy as np

from simulation_paths import robot_assets

SCENE = robot_assets() / "g1/scene_pick.xml"
# Allowed tabletop areas, in meters: xmin, xmax, ymin, ymax.
PICK_AREA = (0.32, 0.36, 0.16, 0.30)
PLACE_AREA = (0.32, 0.36, 0.04, 0.16)
BLOCK_Z = 0.795
# Approximate offset between wrist origin and block, not a physical grasp.
GRASP_OFFSET = np.array([0.09, 0.0, -0.04])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pick", type=float, nargs=2, metavar=("X", "Y"), default=None, help="move only the first block from this pickup position")
    parser.add_argument("--place", type=float, nargs=2, metavar=("X", "Y"), default=None, help="destination for the first block (requires --pick)")
    parser.add_argument("--hand", choices=("rigid", "inspire"), default="rigid", help="select the hand model")
    parser.add_argument("--instruction", help="select one object using the trained CPU language selector and camera")
    parser.add_argument("--camera-detect", action="store_true", help="detect each colored object with the overhead virtual camera before moving it")
    parser.add_argument("--headless", action="store_true", help="run and validate without opening a viewer")
    args = parser.parse_args()
    if args.instruction:
        args.camera_detect = True
    if args.camera_detect and (args.pick is not None or args.place is not None):
        parser.error("--camera-detect cannot be combined with --pick or --place")
    if (args.pick is None) != (args.place is None):
        parser.error("--pick and --place must be provided together")
    jobs = [("block", (.34, .20), (.34, .04)),
            ("can", (.34, .25), (.34, .09)),
            ("ball", (.34, .30), (.34, .14))]
    if args.pick is not None:
        jobs = [("block", args.pick, args.place)]
    if args.instruction:
        from g1_vla_lite import select
        try:
            selected, confidence = select(args.instruction)
        except ValueError as exc:
            parser.error(str(exc))
        jobs = [job for job in jobs if job[0] == selected]
        print(f'Language selector chose {selected} (confidence {confidence:.3f})', flush=True)
    for _, pickup, destination in jobs:
        for label, point, area in (("pickup", pickup, PICK_AREA), ("placement", destination, PLACE_AREA)):
            x, y = point
            if not (area[0] <= x <= area[1] and area[2] <= y <= area[3]):
                parser.error(f"{label} position must be within x={area[0]}..{area[1]}, y={area[2]}..{area[3]} meters")

    scene = SCENE if args.hand == "rigid" else SCENE.parent / "inspire/scene_inspire_assisted.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    wrist = model.body("left_wrist_yaw_link").id
    if not args.camera_detect:
        for name, pickup, _ in jobs:
            body = model.body(name).id
            address = model.jnt_qposadr[model.body_jntadr[body]]
            data.qpos[address:address + 3] = [*pickup, BLOCK_Z]
    names = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]
    joints = np.array([model.joint(n).id for n in names])
    qadr, dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    mujoco.mj_forward(model, data)
    if args.camera_detect:
        from g1_virtual_camera import detect_world, WIDTH, HEIGHT
        detected_jobs = []
        colors = {'block': 'red', 'can': 'blue', 'ball': 'yellow'}
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            for name, _, destination in jobs:
                color = colors[name]
                detection, _ = detect_world(model, data, renderer, color)
                if not detection or 'world_surface_xyz_m' not in detection:
                    raise RuntimeError(f'No {color} object with valid depth was detected')
                surface = np.asarray(detection['world_surface_xyz_m'])
                if abs(surface[2] - (BLOCK_Z + .02)) > .015:
                    raise RuntimeError(f'{color} object surface height {surface[2]:.3f} m is inconsistent with the tabletop object')
                pickup = surface[:2]
                if not (PICK_AREA[0] <= pickup[0] <= PICK_AREA[1] and PICK_AREA[2] <= pickup[1] <= PICK_AREA[3]):
                    raise RuntimeError(f'Detected {color} object at {pickup} is outside the configured pickup area')
                detected_jobs.append((name, pickup, destination))
                print(f'Camera detected {color} {name} surface at {surface} m', flush=True)
        jobs = detected_jobs
    grasp_offset = GRASP_OFFSET if args.hand == 'rigid' else np.array([.16, 0., -.04])
    if args.hand == 'inspire':
        finger_names = [f'L_{finger}_{part}_joint' for finger in ('index', 'middle', 'ring', 'pinky') for part in ('proximal', 'intermediate')]
        finger_names += ['L_thumb_proximal_yaw_joint', 'L_thumb_proximal_pitch_joint', 'L_thumb_intermediate_joint', 'L_thumb_distal_joint']
        finger_qadr = [model.jnt_qposadr[model.joint(name).id] for name in finger_names]
        finger_closed = np.array([.8] * 8 + [.8, .35, .56, .84])
    up = np.array([0., 0., .18])
    viewer = None
    if not args.headless:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)
    try:
        for name, pickup, destination in jobs:
            block = model.body(name).id
            block_qpos = model.jnt_qposadr[model.body_jntadr[block]]
            start = data.xpos[wrist].copy()
            pick = np.array([*pickup, BLOCK_Z]) - grasp_offset
            place = np.array([*destination, BLOCK_Z]) - grasp_offset
            phases = [("approach above block", start, pick + up, 250, False),
                      ("descend", pick + up, pick, 180, False),
                      ("lift", pick, pick + up, 180, True),
                      ("transfer", pick + up, place + up, 180, True),
                      ("lower", place + up, place, 180, True),
                      ("withdraw", place, place + up, 180, False)]
            attachment_offset = None
            for phase, begin, end, steps, carrying in phases:
                if phase == "lift":
                    # Preserve the block's actual position at attachment, avoiding a jump.
                    attachment_offset = data.xpos[block].copy() - data.xpos[wrist]
                    if np.linalg.norm(attachment_offset - grasp_offset) > .03:
                        raise RuntimeError("Hand did not reach the block closely enough to attach")
                # Use the measured attachment offset and actual wrist position
                # to avoid carrying pickup IK error into the placement target.
                if phase in ("transfer", "lower", "withdraw"):
                    place = np.array([*destination, BLOCK_Z]) - attachment_offset
                    begin = data.xpos[wrist].copy()
                    end = place if phase == "lower" else place + up
                if not args.headless:
                    print(f"{name}: {phase}", flush=True)
                for step in range(steps):
                    if viewer is not None and not viewer.is_running():
                        return
                    u = step / (steps - 1)
                    u = u * u * (3 - 2 * u)
                    target = begin * (1 - u) + end * u
                    for _ in range(10):
                        mujoco.mj_forward(model, data)
                        jac = np.zeros((3, model.nv))
                        mujoco.mj_jacBody(model, data, jac, None, wrist)
                        j = jac[:, dofs]
                        delta = j.T @ np.linalg.solve(j @ j.T + .0025 * np.eye(3), target - data.xpos[wrist])
                        data.qpos[qadr] = np.clip(data.qpos[qadr] + np.clip(delta, -.04, .04), model.jnt_range[joints, 0], model.jnt_range[joints, 1])
                    if args.hand == 'inspire':
                        # Kinematic finger animation; attachment remains idealized.
                        if phase == 'descend':
                            closure = .8 * u
                        elif carrying:
                            closure = .8
                        elif phase == 'withdraw':
                            closure = .8 * (1 - u)
                        else:
                            closure = 0.
                        data.qpos[finger_qadr] = closure * finger_closed
                    mujoco.mj_forward(model, data)
                    if carrying:
                        data.qpos[block_qpos:block_qpos + 3] = data.xpos[wrist] + attachment_offset
                        mujoco.mj_forward(model, data)
                    if viewer is not None:
                        viewer.sync()
                        time.sleep(.02)
                error = np.linalg.norm(data.xpos[wrist] - end)
                if error > .025:
                    raise RuntimeError(f"Arm failed during {phase}: {error:.3f} m position error")
            actual = data.xpos[block].copy()
            desired = np.array([*destination, BLOCK_Z])
            placement_error = np.linalg.norm(actual - desired)
            print(f"Placed {name} at {actual.round(3)} m; target {desired.round(3)}; error {placement_error * 1000:.1f} mm. Idealized grasp; kinematic motion.")
            if placement_error > .015:
                raise RuntimeError(f"Placement error for {name} exceeds 15 mm")
        if viewer is not None:
            while viewer.is_running():
                viewer.sync()
                time.sleep(.02)
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
