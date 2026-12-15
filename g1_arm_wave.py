#!/usr/bin/env python3
"""Keep G1 standing while making a slow two-arm wave gesture."""

import math
import threading
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC


MOTOR_COUNT = 29
CONTROL_DT = 0.002
standing_q = None
state_lock = threading.Lock()


def on_low_state(msg: LowState_):
    global standing_q
    with state_lock:
        if standing_q is None:
            standing_q = [msg.motor_state[i].q for i in range(MOTOR_COUNT)]


def set_target(command, index, offset):
    command.motor_cmd[index].q = standing_q[index] + offset


def main():
    ChannelFactoryInitialize(1, "lo")
    subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    subscriber.Init(on_low_state, 10)
    publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
    publisher.Init()

    print("Waiting for G1 to reach its standing pose...")
    while standing_q is None:
        time.sleep(0.01)

    command = unitree_hg_msg_dds__LowCmd_()
    command.mode_machine = 5
    for i, motor in enumerate(command.motor_cmd):
        motor.mode = 0x01
        motor.q = standing_q[i] if i < MOTOR_COUNT else 0.0
        motor.dq = motor.tau = 0.0
        # Strong leg/waist hold; gentler arm and wrist motion.
        motor.kp, motor.kd = (300.0, 8.0) if i < 15 else (40.0, 2.0)
        if i in (20, 21, 27, 28):
            motor.kp, motor.kd = 8.0, 1.0

    crc = CRC()
    start = time.monotonic()
    print("Waving both arms. Press Ctrl+C to stop.")
    try:
        while True:
            t = time.monotonic() - start
            shoulder = 0.35 * math.sin(0.7 * t)
            elbow_left = 0.55 + 0.25 * math.sin(2.4 * t)
            elbow_right = 0.55 + 0.25 * math.sin(2.4 * t + math.pi)
            wrist = math.sin(3.0 * t)

            # Left arm: shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw.
            set_target(command, 15, shoulder)
            set_target(command, 16, 0.25 * math.sin(0.7 * t))
            set_target(command, 18, elbow_left)
            set_target(command, 19, 0.60 * wrist)
            set_target(command, 20, 0.25 * wrist)
            set_target(command, 21, 0.30 * wrist)

            # Right arm mirrors the left arm.
            set_target(command, 22, shoulder)
            set_target(command, 23, -0.25 * math.sin(0.7 * t))
            set_target(command, 25, elbow_right)
            set_target(command, 26, -0.60 * wrist)
            set_target(command, 27, -0.25 * wrist)
            set_target(command, 28, -0.30 * wrist)

            command.crc = crc.Crc(command)
            publisher.Write(command)
            time.sleep(CONTROL_DT)
    except KeyboardInterrupt:
        print("Stopped. The simulator remains at the last commanded pose.")


if __name__ == "__main__":
    main()
