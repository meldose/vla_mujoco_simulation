#!/usr/bin/env python3
"""Send a captured observation to Unitree's VLA server without executing actions.

The caller must supply a separately validated checkpoint-specific state vector.
The current simulator capture does not establish that mapping.
"""
import argparse
import base64
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np


def encode_array(value):
    arr = np.ascontiguousarray(value)
    if arr.dtype.hasobject:
        raise ValueError('Object arrays are not supported')
    return {'__numpy__': base64.b64encode(arr.tobytes()).decode('ascii'),
            'dtype': np.lib.format.dtype_to_descr(arr.dtype), 'shape': list(arr.shape)}


def decode_array(obj):
    if '__numpy__' not in obj:
        return obj
    dtype = np.dtype(obj['dtype'])
    if dtype.hasobject:
        raise ValueError('Object arrays are not supported')
    return np.frombuffer(base64.b64decode(obj['__numpy__'], validate=True), dtype=dtype).reshape(obj['shape'])


def load_observation(path, state_path, expected_state_dim, instruction=None):
    with np.load(path, allow_pickle=False) as archive:
        full = archive['virtual_realsense_rgb'].copy()
        wrist = archive['left_wrist_camera_rgb'].copy()
        metadata = json.loads(str(archive['metadata_json']))
    for name, image in [('full_image', full), ('wrist_image', wrist)]:
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f'{name} must be an H x W x 3 uint8 RGB image')
    state = np.load(state_path, allow_pickle=False)
    if state.shape != (expected_state_dim,) or not np.issubdtype(state.dtype, np.number) or not np.isfinite(state).all():
        raise ValueError(f'State must be a finite numeric vector with shape ({expected_state_dim},)')
    return {'observations': [{'full_image': full, 'wrist_image': wrist,
                              'state': state.astype(np.float32),
                              'instruction': instruction or metadata['instruction']}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation', type=Path, default=Path('/tmp/g1_vla_observation.npz'))
    parser.add_argument('--state', type=Path, help='validated checkpoint-specific state vector (.npy)')
    parser.add_argument('--state-dim', type=int, help='expected dimension of the selected checkpoint')
    parser.add_argument('--self-test', action='store_true', help='test serialization with synthetic state; no server or motion')
    parser.add_argument('--server', default='http://127.0.0.1:8777', help='Unitree VLA server base URL')
    parser.add_argument('--instruction')
    parser.add_argument('--check-only', action='store_true', help='validate inputs without contacting a server')
    parser.add_argument('--output', type=Path, default=Path('/tmp/g1_vla_actions.npy'))
    args = parser.parse_args()
    if args.self_test:
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        state = np.zeros(23, dtype=np.float32)
        payload = {'observations': [{'full_image': image, 'wrist_image': image,
                                     'state': state, 'instruction': 'test'}]}
        decoded = json.loads(json.dumps(payload, default=encode_array), object_hook=decode_array)
        obs = decoded['observations'][0]
        if not (np.array_equal(obs['full_image'], image) and np.array_equal(obs['wrist_image'], image)
                and np.array_equal(obs['state'], state)):
            raise RuntimeError('NumPy JSON serialization failed')
        print('Serialization self-test passed with synthetic data; no model server or robot motion.')
        return
    if args.state is None or args.state_dim is None:
        parser.error('--state and --state-dim are required unless --self-test is used')
    if args.state_dim <= 0:
        parser.error('--state-dim must be positive')
    try:
        payload = load_observation(args.observation, args.state, args.state_dim, args.instruction)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    if args.check_only:
        print(f'Valid image and state shapes; state dimension {args.state_dim}. State semantics are not validated.')
        return
    encoded = json.dumps(payload, default=encode_array).encode('utf-8')
    request = Request(args.server.rstrip('/') + '/act', data=encoded,
                      headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urlopen(request, timeout=120) as response:
            result = json.loads(response.read(), object_hook=decode_array)
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        raise SystemExit(f'VLA server request failed: {exc}') from exc
    if isinstance(result, str):
        raise SystemExit(f'VLA server returned an error: {result}')
    actions = np.asarray(result)
    if not np.issubdtype(actions.dtype, np.number) or actions.ndim != 2 or not np.isfinite(actions).all():
        raise SystemExit('VLA server response was not a finite 2D numeric action array')
    np.save(args.output, actions)
    print(f'Saved action array {actions.shape} to {args.output}. No action was executed.')


if __name__ == '__main__':
    main()
