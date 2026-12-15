#!/usr/bin/env python3
"""Detect a colored object in aligned RealSense color and depth frames.

Positions are in camera coordinates (x right, y down, z forward), in meters.
No robot commands are published.
"""
import argparse
import json
import sys

import cv2
import numpy as np

RANGES = {
    'red': [((0, 100, 70), (10, 255, 255)), ((170, 100, 70), (179, 255, 255))],
    'green': [((35, 80, 60), (85, 255, 255))],
    'blue': [((90, 90, 60), (135, 255, 255))],
    'yellow': [((20, 100, 80), (35, 255, 255))],
}


def detect(image, color, min_area):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in RANGES[color]:
        mask |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < min_area:
        return None, mask
    x, y, w, h = cv2.boundingRect(contour)
    # A bounding-box centre can lie outside a crescent-shaped object or in a
    # hole. Pick the foreground pixel nearest the contour centroid instead.
    selected = np.zeros_like(mask)
    cv2.drawContours(selected, [contour], -1, 255, cv2.FILLED)
    selected = cv2.bitwise_and(selected, mask)
    ys, xs = np.nonzero(selected)
    moments = cv2.moments(contour)
    cx = moments['m10'] / moments['m00'] if moments['m00'] else x + w / 2
    cy = moments['m01'] / moments['m00'] if moments['m00'] else y + h / 2
    index = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
    return {'color': color, 'pixel': [int(xs[index]), int(ys[index])],
            'bbox': [x, y, w, h], 'area_px': round(area, 1)}, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--color', choices=RANGES, default='red')
    parser.add_argument('--min-area', type=float, default=300)
    parser.add_argument('--image', help='test color detection on an image instead of a camera')
    parser.add_argument('--no-window', action='store_true', help='print JSON instead of opening a window (requires --image)')
    args = parser.parse_args()
    if args.no_window and not args.image:
        parser.error('--no-window requires --image')
    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            parser.error(f'cannot read image: {args.image}')
        result, _ = detect(image, args.color, args.min_area)
        print(json.dumps(result))
        if args.no_window:
            return 0 if result else 1
    else:
        try:
            import pyrealsense2 as rs
        except ImportError:
            raise SystemExit('Missing pyrealsense2 in .venv. Install the RealSense Python SDK and connect a depth camera.')
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        try:
            pipeline.start(config)
        except RuntimeError as exc:
            raise SystemExit(f'Cannot start RealSense camera: {exc}') from exc
        align = rs.align(rs.stream.color)
    try:
        while True:
            if not args.image:
                frames = align.process(pipeline.wait_for_frames(5000))
                color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue
                image = np.asanyarray(color_frame.get_data()).copy()
                result, mask = detect(image, args.color, args.min_area)
                if result:
                    u, v = result['pixel']
                    # Median valid depths within the detected mask near its center.
                    raw = np.asanyarray(depth_frame.get_data())
                    x0, x1 = max(0, u-5), min(raw.shape[1], u+6)
                    y0, y1 = max(0, v-5), min(raw.shape[0], v+6)
                    patch = raw[y0:y1, x0:x1]
                    valid = patch[(patch > 0) & (mask[y0:y1, x0:x1] > 0)]
                    if valid.size:
                        depth = float(np.median(valid) * depth_frame.get_units())
                        intr = depth_frame.profile.as_video_stream_profile().intrinsics
                        result['camera_xyz_m'] = rs.rs2_deproject_pixel_to_point(intr, [u, v], depth)
                        result['camera_xyz_m'] = [round(float(value), 4) for value in result['camera_xyz_m']]
                    else:
                        result['camera_xyz_m'] = None
                    print(json.dumps(result), flush=True)
            if result:
                x, y, w, h = result['bbox']
                cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(image, str(result.get('camera_xyz_m', result['pixel'])), (x, max(20, y-8)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
            cv2.imshow('RealSense object detection - press q to quit', image)
            if cv2.waitKey(0 if args.image else 1) & 0xff in (ord('q'), 27) or args.image:
                break
    finally:
        if not args.image:
            pipeline.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == '__main__':
    sys.exit(main())
