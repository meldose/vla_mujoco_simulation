#!/usr/bin/env python3
"""Launch a simulated G1 grasp attempt with an explicit grasp mode."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('assisted', 'inspire'), default='assisted',
                        help='assisted: idealized attachment; inspire: experimental physical contact')
    parser.add_argument('--hand', choices=('rigid', 'inspire'), default='rigid', help='hand model for assisted mode')
    parser.add_argument('--instruction', help='assisted mode: choose red block, blue can, or yellow ball')
    parser.add_argument('--headless', action='store_true', help='run without graphical windows')
    args = parser.parse_args()
    if args.mode == 'inspire' and args.hand != 'rigid':
        parser.error('--hand is only used in assisted mode')
    if args.mode == 'inspire' and args.instruction:
        parser.error('--instruction is available only in assisted mode')
    if args.mode == 'assisted':
        command = [sys.executable, str(HERE / 'g1_table_pick.py'), '--hand', args.hand]
        if args.instruction:
            command.extend(['--instruction', args.instruction])
        else:
            command.append('--camera-detect')
        print('Assisted mode: camera detection and an idealized grasp attachment.', flush=True)
    else:
        command = [sys.executable, str(HERE / 'g1_inspire_pick.py')]
        print('Inspire mode: experimental contact grasp; it may fail to lift.', flush=True)
    if args.headless:
        command.append('--headless')
    try:
        return subprocess.run(command, check=False).returncode
    except KeyboardInterrupt:
        print('Stopped.', file=sys.stderr)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
