#!/usr/bin/env python3
"""Set Go2 body height using the legacy (< 1.1.6) sport API."""
import argparse
import json
import math

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.sport.sport_client import SportClient

BODY_HEIGHT_API = 1013

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('height', type=float, nargs='?', help='desired nominal body height in metres (0.15 to 0.36); omit for interactive mode')
    parser.add_argument('--interface', default='eth4', help='robot-facing interface (default: eth4)')
    parser.add_argument('--domain', type=int, default=0)
    parser.add_argument('--legacy-version', action='store_true', help='confirm robot software is older than 1.1.6')
    parser.add_argument('--dry-run', action='store_true', help='show the request without connecting or moving')
    args = parser.parse_args()
    def offset_for(height):
        if not math.isfinite(height) or not 0.15 <= height <= 0.36:
            raise ValueError('height must be between 0.15 and 0.36 metres')
        return round(height - 0.33, 5)
    if args.height is not None:
        try:
            offset = offset_for(args.height)
        except ValueError as exc:
            parser.error(str(exc))
        print(f'Target: {args.height:.3f} m; BodyHeight offset: {offset:+.3f} m', flush=True)
    if args.dry_run:
        if args.height is None:
            parser.error('--dry-run requires a height')
        return 0
    if not args.legacy_version:
        parser.error('check the robot software version; use --legacy-version only for versions below 1.1.6')
    ChannelFactoryInitialize(args.domain, args.interface)
    client = SportClient()
    client.SetTimeout(10.0)
    client.Init()
    client._RegistApi(BODY_HEIGHT_API, 0)
    def send(value):
        code, _ = client._Call(BODY_HEIGHT_API, json.dumps({'data': value}))
        print(f'BodyHeight service return code: {code}', flush=True)
        if code == 3203:
            print('The robot reports that legacy BodyHeight is not implemented. Stop using this command and check the robot software and supported motion API.', flush=True)
        return code
    if args.height is not None:
        return 0 if send(offset) == 0 else 1
    print('Enter a height in metres (0.15–0.36), or q to quit.', flush=True)
    while True:
        try:
            value = input('Height (m): ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if value.lower() in ('q', 'quit', 'exit'):
            break
        try:
            height = float(value)
            offset = offset_for(height)
        except ValueError as exc:
            print(f'Invalid height: {exc}')
            continue
        print(f'Requesting {height:.3f} m (offset {offset:+.3f} m).', flush=True)
        if send(offset) == 3203:
            return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
