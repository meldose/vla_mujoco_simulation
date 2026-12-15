#!/usr/bin/env python3
"""Simulator-only G1 boxing demonstration over loopback DDS.

Run through ``./run_g1_boxing.sh`` while the C++ G1 MuJoCo simulator is open.
This intentionally uses domain 1 and interface ``lo`` only; it cannot target a
physical G1.
"""

import math
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from simulation_paths import robot_assets

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
from unitree_sdk2py.utils.crc import CRC


MOTOR_COUNT = 29
DT = 0.004
LEFT_ARM = (15, 16, 17, 18, 19, 20, 21)
RIGHT_ARM = (22, 23, 24, 25, 26, 27, 28)


def require_selected_cyclonedds():
    """Ensure the Python DDS binding and its C library came from one install."""
    home = os.environ.get("CYCLONEDDS_HOME")
    if not home:
        raise RuntimeError("CYCLONEDDS_HOME is unset; use ./run_g1_boxing.sh")
    expected = str((Path(home) / "lib" / "libddsc.so").resolve())
    maps = Path("/proc/self/maps").read_text()
    if not any(expected in line for line in maps.splitlines() if "libddsc.so" in line):
        raise RuntimeError("The selected CycloneDDS library is not loaded; use ./run_g1_boxing.sh")


def model_home(model_path):
    model = mujoco.MjModel.from_xml_path(str(model_path))
    return np.array([
        model.qpos0[int(model.jnt_qposadr[int(model.actuator_trnid[index, 0])])]
        for index in range(MOTOR_COUNT)
    ])


class JointRamp:
    def __init__(self, q_start, speed=1.4):
        self.q = np.asarray(q_start, dtype=float).copy()
        self.speed = speed

    def update(self, target):
        maximum_step = self.speed * DT
        self.q += np.clip(np.asarray(target) - self.q, -maximum_step, maximum_step)
        return self.q


def set_arm(target, indices, shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll):
    target[indices[0]] = shoulder_pitch
    target[indices[1]] = shoulder_roll
    target[indices[2]] = shoulder_yaw
    target[indices[3]] = elbow
    target[indices[4]] = wrist_roll


def boxing_pose(home, t):
    """Guard pose plus alternating 0.9-second jabs in joint space."""
    q = home.copy()
    # A compact guard: elbows bent and hands in front of the torso.
    set_arm(q, LEFT_ARM, 0.38, 0.22, 0.00, 0.95, 0.0)
    set_arm(q, RIGHT_ARM, 0.38, -0.22, 0.00, 0.95, 0.0)

    cycle = t % 1.8
    # Smooth 0 -> 1 -> 0 jab envelope; left then right.
    side_phase = cycle / 0.9 if cycle < 0.9 else (cycle - 0.9) / 0.9
    jab = math.sin(math.pi * side_phase) ** 2
    left_jab = cycle < 0.9
    if left_jab:
        set_arm(q, LEFT_ARM, 0.38 - 0.55 * jab, 0.22, -0.10 * jab, 0.95 - 0.72 * jab, 0.15 * jab)
        q[12] = 0.10 * jab  # waist yaw counters the punch
    else:
        set_arm(q, RIGHT_ARM, 0.38 - 0.55 * jab, -0.22, 0.10 * jab, 0.95 - 0.72 * jab, -0.15 * jab)
        q[12] = -0.10 * jab
    return q


def main():
    require_selected_cyclonedds()
    project = robot_assets()
    home = model_home(project / "g1" / "scene.xml")

    ChannelFactoryInitialize(1, "lo")
    publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
    publisher.Init()
    command = unitree_hg_msg_dds__LowCmd_()
    command.mode_machine = 5
    for index, motor in enumerate(command.motor_cmd):
        motor.mode = 0x01
        motor.q = float(home[index]) if index < MOTOR_COUNT else 0.0
        motor.dq = motor.tau = 0.0
        motor.kp, motor.kd = (180.0, 5.0) if index < 15 else (35.0, 1.5)
        if index in (20, 21, 27, 28):
            motor.kp, motor.kd = (10.0, 0.8)

    ramp = JointRamp(home)
    crc = CRC()
    start = time.monotonic()
    print("G1 simulation boxing demo active. Press Ctrl+C to stop.")
    try:
        while True:
            target = boxing_pose(home, time.monotonic() - start)
            q = ramp.update(target)
            for index in range(MOTOR_COUNT):
                command.motor_cmd[index].q = float(q[index])
            command.crc = crc.Crc(command)
            publisher.Write(command)
            time.sleep(DT)
    except KeyboardInterrupt:
        print("Stopped. The simulator will release commands after its DDS timeout.")


if __name__ == "__main__":
    main()
