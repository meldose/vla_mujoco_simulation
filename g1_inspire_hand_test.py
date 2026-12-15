#!/usr/bin/env python3
"""Isolated contact experiment: pre-position a block in the G1 Inspire hand.

This is not a table pickup: gravity starts disabled while the fingers close.
After closure, gravity is enabled for three seconds. No attachment is used.
"""
import argparse
from pathlib import Path
import time

import mujoco
import numpy as np

from simulation_paths import robot_assets

SCENE = robot_assets() / 'g1/inspire/scene_inspire_pick.xml'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--capsule-collisions', action='store_true', help='use experimental approximate finger collision capsules')
    parser.add_argument('--fix-wrist', action='store_true', help='secure wrist to a fixed test fixture')
    parser.add_argument('--support-arm', action='store_true', help='apply gravity compensation to robot body joints for isolated hand testing')
    parser.add_argument('--mass', type=float, default=.05, help='block mass in kg (default .05)')
    parser.add_argument('--friction', type=float, default=1.5, help='block sliding friction (default 1.5)')
    parser.add_argument('--finger-friction', type=float, default=1.0, help='finger sliding friction (default 1.0)')
    parser.add_argument('--position', type=float, nargs=3, default=(.36, .11, .91), metavar=('X', 'Y', 'Z'))
    parser.add_argument('--finger-bend', type=float, default=1.2)
    parser.add_argument('--thumb-bend', type=float, default=.45)
    parser.add_argument('--thumb-yaw', type=float, default=1.0)
    args = parser.parse_args()
    scene = SCENE.with_name('scene_inspire_capsules.xml') if args.capsule_collisions else SCENE
    model = mujoco.MjModel.from_xml_path(str(scene))
    if args.mass <= 0 or args.friction < 0 or args.finger_friction < 0:
        parser.error('mass must be positive and friction values must be nonnegative')
    if not (0 <= args.finger_bend <= 1.7 and 0 <= args.thumb_bend <= .5 and -.1 <= args.thumb_yaw <= 1.3):
        parser.error('finger or thumb command is outside the actuator range')
    body = model.body('block').id
    model.body_mass[body] = args.mass
    model.geom_friction[model.geom('block_geom').id, 0] = args.friction
    for geom in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom]) or ''
        if name.startswith(('L_thumb_', 'L_index_', 'L_middle_', 'L_ring_', 'L_pinky_')):
            model.geom_friction[geom, 0] = args.finger_friction
    data = mujoco.MjData(model)
    if args.fix_wrist:
        data.eq_active[model.equality('wrist_test_fixture').id] = 1
    addr = model.jnt_qposadr[model.body_jntadr[body]]
    block_geom = model.geom('block_geom').id
    data.qpos[addr:addr+3] = args.position
    fingers = [model.actuator(f'L_{name}_proximal_joint_servo').id for name in ('index', 'middle', 'ring', 'pinky')]
    data.ctrl[fingers] = args.finger_bend
    data.ctrl[model.actuator('L_thumb_proximal_pitch_joint_servo').id] = args.thumb_bend
    data.ctrl[model.actuator('L_thumb_proximal_yaw_joint_servo').id] = args.thumb_yaw
    print(f'MuJoCo {mujoco.__version__}; mass={args.mass} kg, block friction={args.friction}, finger friction={args.finger_friction}', flush=True)
    supported_dofs = []
    for joint in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint) or ''
        if name.endswith('_joint') and not name.startswith(('L_', 'R_')):
            supported_dofs.append(model.jnt_dofadr[joint])
    model.opt.gravity[:] = 0
    mujoco.mj_forward(model, data)
    initial_penetration = max((max(0., -contact.dist) for contact in data.contact
                               if block_geom in (contact.geom1, contact.geom2)), default=0.)
    if initial_penetration > .001:
        print(f'Initial block penetration: {initial_penetration:.4f} m; this pose is not a valid contact test.', flush=True)
    viewer = None
    if not args.headless:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)
    try:
        initial = None
        for i in range(3600):
            if viewer is not None and not viewer.is_running():
                return 1
            if i == 600:
                initial = data.qpos[addr:addr+3].copy()
                touching = set()
                for contact in data.contact:
                    if block_geom in (contact.geom1, contact.geom2):
                        other = contact.geom2 if contact.geom1 == block_geom else contact.geom1
                        contact_body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[other]) or 'world'
                        touching.add(contact_body)
                print(f'Contacts before gravity: {sorted(touching)}', flush=True)
                model.opt.gravity[2] = -9.81
            if args.support_arm:
                mujoco.mj_forward(model, data)
                data.qfrc_applied[supported_dofs] = data.qfrc_bias[supported_dofs]
            mujoco.mj_step(model, data)
            if viewer is not None and i % 20 == 0:
                viewer.sync()
                time.sleep(.02)
        contacts = set()
        for c in data.contact:
            if block_geom in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == block_geom else c.geom1
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[other]) or ''
                contacts.add(name or 'world')
        final = data.qpos[addr:addr+3].copy()
        print(f'At gravity-on: {initial.round(4)}; after 3 s: {final.round(4)}; contacts: {sorted(contacts)}')
        thumb_contact = any(name.startswith('L_thumb_') for name in contacts)
        opposing_contact = any(name.startswith(('L_index_', 'L_middle_', 'L_ring_', 'L_pinky_')) for name in contacts)
        if initial_penetration > .001 or final[2] < .815 or initial[2] - final[2] > .02 or not (thumb_contact and opposing_contact):
            print('Hold failed: check initial penetration, block slip, and simultaneous thumb/opposing-finger contact.')
            return 1
        print('Block remained elevated with thumb and opposing-finger contact.')
        return 0
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == '__main__':
    raise SystemExit(main())
