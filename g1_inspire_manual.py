#!/usr/bin/env python3
"""Manually control the G1 left arm and Inspire hand in MuJoCo."""
import argparse
from pathlib import Path
import time
import tkinter as tk

import mujoco
import numpy as np

from simulation_paths import robot_assets

SCENE = robot_assets() / 'g1/inspire/scene_inspire_pick.xml'
CONTROLS = [
    ('Shoulder pitch', 'left_shoulder_pitch_joint', -1.6, 1.6, 0),
    ('Shoulder roll', 'left_shoulder_roll_joint', -.5, 1.6, 0),
    ('Shoulder yaw', 'left_shoulder_yaw_joint', -1.6, 1.6, 0),
    ('Elbow', 'left_elbow_joint', -1.0, 2.0, 0),
    ('Wrist roll', 'left_wrist_roll_joint', -1.5, 1.5, 0),
    ('Wrist pitch', 'left_wrist_pitch_joint', -1.4, 1.4, 0),
    ('Wrist yaw', 'left_wrist_yaw_joint', -1.4, 1.4, 0),
    ('Thumb rotation', 'L_thumb_proximal_yaw_joint', -.1, 1.3, 0),
    ('Thumb bend', 'L_thumb_proximal_pitch_joint', 0, .5, 0),
    ('Index', 'L_index_proximal_joint', 0, 1.7, 0),
    ('Middle', 'L_middle_proximal_joint', 0, 1.7, 0),
    ('Ring', 'L_ring_proximal_joint', 0, 1.7, 0),
    ('Pinky', 'L_pinky_proximal_joint', 0, 1.7, 0),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless-check', action='store_true', help='check controls and run physics without opening windows')
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    ids = [model.actuator(name + '_servo').id for _, name, *_ in CONTROLS]
    if args.headless_check:
        data.ctrl[ids] = [row[4] for row in CONTROLS]
        for _ in range(1000):
            mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            raise RuntimeError('Simulation state is not finite')
        print(f'{len(ids)} manual controls loaded; block height {data.body("block").xpos[2]:.3f} m')
        return

    from mujoco import viewer as mj_viewer
    try:
        panel = tk.Tk()
    except tk.TclError as exc:
        raise SystemExit(f'Cannot open the control window: {exc}. Run from a graphical desktop session.') from exc
    panel.title('G1 Inspire manual controls')
    panel.geometry('720x650+30+30')
    panel.attributes('-topmost', True)
    tk.Label(panel, text='Move sliders slowly. Physical contact controls the block.').grid(row=0, column=0, columnspan=2)
    sliders = []
    for index, (label, _, low, high, default) in enumerate(CONTROLS):
        slider = tk.Scale(panel, label=label, from_=low, to=high, resolution=.01,
                          orient=tk.HORIZONTAL, length=300)
        slider.set(default)
        slider.grid(row=1 + index // 2, column=index % 2, padx=8, sticky='ew')
        sliders.append(slider)
    panel.update_idletasks()
    panel.update()
    panel.lift()
    print('Control window: G1 Inspire manual controls. Close either window to stop.', flush=True)
    running = True

    def close():
        nonlocal running
        running = False

    panel.protocol('WM_DELETE_WINDOW', close)
    try:
        with mj_viewer.launch_passive(model, data) as viewer:
            panel.lift()
            panel.focus_force()
            while running and viewer.is_running():
                frame = time.monotonic()
                panel.update_idletasks()
                panel.update()
                data.ctrl[ids] = [slider.get() for slider in sliders]
                for _ in range(20):
                    mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(max(0, .02 - (time.monotonic() - frame)))
    finally:
        panel.destroy()


if __name__ == '__main__':
    main()
