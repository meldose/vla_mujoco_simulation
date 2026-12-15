#!/usr/bin/env python3
"""Read a simulated overhead RGB-D camera and locate the colored tabletop block."""
import argparse
import json
import sys
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np

from simulation_paths import robot_assets

from realsense_detect import detect

SCENE = robot_assets() / 'g1/inspire/scene_inspire_pick.xml'
WIDTH, HEIGHT = 640, 480


def detect_world(model, data, renderer, color='red', camera='virtual_realsense'):
    """Detect the visible block surface in the current simulation state."""
    cam = model.camera(camera).id
    focal = HEIGHT / (2 * np.tan(np.deg2rad(model.cam_fovy[cam]) / 2))
    renderer.update_scene(data, camera=cam)
    renderer.disable_depth_rendering()
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    depth = renderer.render().copy()
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    result, mask = detect(image, color, 100)
    if result:
        u, v = result['pixel']
        patch = depth[max(0,v-3):v+4, max(0,u-3):u+4]
        valid = patch[np.isfinite(patch) & (patch > 0) & (mask[max(0,v-3):v+4, max(0,u-3):u+4] > 0)]
        if valid.size:
            z = float(np.median(valid))
            local = np.array([(u-WIDTH/2)*z/focal, -(v-HEIGHT/2)*z/focal, -z])
            world = data.cam_xpos[cam] + data.cam_xmat[cam].reshape(3,3) @ local
            result['camera_xyz_m'] = [round(float(local[0]), 4), round(float(-local[1]), 4), round(z, 4)]
            result['world_surface_xyz_m'] = [round(float(x), 4) for x in world]
    return result, image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, default=SCENE, help='MuJoCo scene to render')
    parser.add_argument('--camera', choices=['virtual_realsense', 'left_wrist_camera'], default='virtual_realsense')
    parser.add_argument('--color', choices=['red', 'green', 'blue', 'yellow'], default='red')
    parser.add_argument('--headless', action='store_true', help='render one frame and print the detected position')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--show-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    try:
        if args.worker:
            camera_window = None
            label = None
            wrist_label = None
            if args.show_worker:
                import tkinter as tk
                camera_window = tk.Tk()
                camera_window.title('Virtual camera detection')
                label = tk.Label(camera_window)
                label.pack(side=tk.LEFT)
                wrist_label = tk.Label(camera_window)
                wrist_label.pack(side=tk.RIGHT)
                camera_window.protocol('WM_DELETE_WINDOW', camera_window.withdraw)
            for line in sys.stdin:
                request = json.loads(line)
                data.qpos[:] = request['qpos']
                mujoco.mj_forward(model, data)
                result, image = detect_world(model, data, renderer, args.color, args.camera)
                wrist_result, wrist_image = detect_world(model, data, renderer, args.color, 'left_wrist_camera')
                if args.show_worker:
                    if result:
                        x, y, w, h = result['bbox']
                        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
                        cv2.putText(image, str(result.get('world_surface_xyz_m', 'no depth')),
                                    (x, max(20, y-8)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,0), 1)
                    rgb_display = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    ppm = f'P6 {WIDTH} {HEIGHT} 255\n'.encode() + rgb_display.tobytes()
                    photo = tk.PhotoImage(data=ppm, format='PPM')
                    label.configure(image=photo)
                    label.image = photo
                    if wrist_result:
                        x, y, w, h = wrist_result['bbox']
                        cv2.rectangle(wrist_image, (x, y), (x+w, y+h), (0,255,0), 2)
                        cv2.putText(wrist_image, str(wrist_result.get('camera_xyz_m', 'no depth')),
                                    (x, max(20,y-8)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,0), 1)
                    else:
                        cv2.putText(wrist_image, 'Block not visible', (10,25), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,255), 2)
                    wrist_rgb = cv2.cvtColor(wrist_image, cv2.COLOR_BGR2RGB)
                    wrist_ppm = f'P6 {WIDTH} {HEIGHT} 255\n'.encode() + wrist_rgb.tobytes()
                    wrist_photo = tk.PhotoImage(data=wrist_ppm, format='PPM')
                    wrist_label.configure(image=wrist_photo)
                    wrist_label.image = wrist_photo
                    camera_window.update_idletasks()
                    camera_window.update()
                print(json.dumps({'overhead': result, 'wrist': wrist_result}), flush=True)
            if camera_window is not None:
                camera_window.destroy()
            return 0
        while True:
            result, image = detect_world(model, data, renderer, args.color, args.camera)
            if result:
                x, y, w, h = result['bbox']
                cv2.rectangle(image, (x, y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(image, str(result.get('world_surface_xyz_m')), (x,max(20,y-8)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,0), 1)
            if args.headless:
                print(json.dumps(result))
                return 0 if result and 'world_surface_xyz_m' in result else 1
            cv2.imshow('Virtual RGB-D camera - q to quit', image)
            if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                break
            for _ in range(20):
                mujoco.mj_step(model, data)
            time.sleep(.02)
    finally:
        renderer.close()
        if not args.headless and not args.worker:
            cv2.destroyAllWindows()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
