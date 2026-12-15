#!/usr/bin/env python3
"""Move G1's left elbow while holding every other simulated joint in place."""

import math
import threading
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC


DOMAIN_ID = 1
INTERFACE = "lo"
MOTOR_COUNT = 29
LEFT_ELBOW = 18
CONTROL_DT = 0.002
KP = 300.0
KD = 8.0

latest_q = None
state_lock = threading.Lock()


def on_low_state(msg: LowState_):
    global latest_q
    with state_lock:
        latest_q = [msg.motor_state[i].q for i in range(MOTOR_COUNT)]


def main():
    ChannelFactoryInitialize(DOMAIN_ID, INTERFACE)

    state_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    state_subscriber.Init(on_low_state, 10)
    publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
    publisher.Init()

    print("Waiting for the G1 simulator state...")
    while True:
        with state_lock:
            if latest_q is not None:
                standing_q = latest_q.copy()
                break
        time.sleep(0.01)

    command = unitree_hg_msg_dds__LowCmd_()
    command.mode_machine = 5  # G1 29-DOF mode
    for i in range(len(command.motor_cmd)):
        motor = command.motor_cmd[i]
        motor.mode = 0x01
        motor.q = standing_q[i] if i < MOTOR_COUNT else 0.0
        motor.dq = 0.0
        motor.kp = KP if i < MOTOR_COUNT else 0.0
        motor.kd = KD if i < MOTOR_COUNT else 0.0
        motor.tau = 0.0

    crc = CRC()
    start = time.monotonic()
    print("Moving the left elbow. Press Ctrl+C to stop.")
    try:
        while True:
            elapsed = time.monotonic() - start
            command.motor_cmd[LEFT_ELBOW].q = standing_q[LEFT_ELBOW] + 0.35 * math.sin(0.8 * elapsed)
            command.crc = crc.Crc(command)
            publisher.Write(command)
            time.sleep(CONTROL_DT)
    except KeyboardInterrupt:
        print("Stopped. The simulator will keep the last commanded pose.")


if __name__ == "__main__":
    main()
