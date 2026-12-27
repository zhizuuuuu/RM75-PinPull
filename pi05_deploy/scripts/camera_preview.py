#!/usr/bin/env python3
"""Preview explicitly selected Windows cameras without importing the robot SDK.

UVC devices are selected by exact USB serial number. This program uses only
the roles explicitly provided by the user and never writes deployment config.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared import clock
from client.windows_cameras import enumerate_cameras, resolve_serial


def _serial(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError('Camera serial must not be empty')
    return value.strip()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left-serial', type=_serial, help='Exact USB serial of the left external camera')
    parser.add_argument('--right-serial', type=_serial, help='Exact USB serial of the right external camera')
    parser.add_argument('--list-devices', action='store_true',
                        help='List DirectShow/USB identities only; do not open camera streams')
    parser.add_argument('--realsense', action='store_true', help='Also inspect a RealSense colour stream')
    parser.add_argument('--realsense-serial', '--serial', dest='serial', type=_serial,
                        help='Explicit RealSense serial; required when multiple devices are connected')
    parser.add_argument('--outdir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'reports' / 'camera_preview')
    parser.add_argument('--seconds', type=float, default=10.0, help='Preview duration; press Q or Esc to finish sooner')
    parser.add_argument('--no-display', action='store_true', help='Save snapshots and metadata without GUI windows')
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--focus', type=float, default=70.0)
    parser.add_argument('--zoom', type=float, default=140.0)
    parser.add_argument('--warmup-frames', type=int, default=10)
    parser.add_argument('--uvc-startup-timeout-ms', type=int, default=0,
                        help='Retry missing UVC frames before the first success (ms); 0 disables retries. '
                             'Cannot interrupt a blocking native camera read.')
    parser.add_argument('--realsense-startup-timeout-ms', type=int, default=2000,
                        help='Wait for the first RealSense colour frame (ms); diagnostic override only')
    parser.add_argument('--realsense-frame-timeout-ms', type=int, default=2000,
                        help='Wait for each subsequent RealSense frame (ms)')
    args = parser.parse_args(argv)
    selected = [serial for serial in (args.left_serial, args.right_serial) if serial]
    if not selected and not args.realsense and not args.list_devices:
        parser.error('Select --left-serial/--right-serial and/or --realsense, or use --list-devices')
    if len({serial.casefold() for serial in selected}) != len(selected):
        parser.error('Left and right camera serials must be different')
    if args.list_devices and (selected or args.realsense):
        parser.error('--list-devices cannot be combined with streaming options')
    if args.serial and not args.realsense:
        parser.error('--serial requires --realsense')
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds must be finite and positive')
    if min(args.width, args.height, args.fps) < 1 or args.warmup_frames < 0:
        parser.error('Resolution/FPS must be positive; warmup count must be nonnegative')
    if not math.isfinite(args.focus) or not math.isfinite(args.zoom):
        parser.error('Focus and zoom must be finite')
    if not 0 <= args.uvc_startup_timeout_ms <= 60000:
        parser.error('uvc_startup_timeout_ms must be between 0 and 60000 ms')
    for name in ('realsense_startup_timeout_ms', 'realsense_frame_timeout_ms'):
        if not 0 < getattr(args, name) <= 60000:
            parser.error(f'{name} must be between 1 and 60000 ms')
    return args


def _fourcc(code: float) -> str:
    integer = int(code)
    return ''.join(chr((integer >> (8 * i)) & 255) for i in range(4)).rstrip('\x00')


def _finite(value: float):
    return float(value) if math.isfinite(value) else None


def _annotate(cv2, bgr, label: str):
    image = bgr.copy()
    cv2.putText(image, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, .85, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, .85, (0, 255, 255), 2, cv2.LINE_AA)
    return image


def _save_png(cv2, path: Path, bgr) -> None:
    # Path.write_bytes supports Unicode/UNC paths independently of cv2's filename
    # handling on Windows builds.
    success, encoded = cv2.imencode('.png', bgr)
    if not success:
        raise RuntimeError(f'Failed to encode camera snapshot: {path}')
    path.write_bytes(encoded.tobytes())


class UVCPreview:
    def __init__(self, args, serial, cv2, metadata=None, role=None):
        self.cv2 = cv2
        safe_serial = re.sub(r'[^A-Za-z0-9_-]', '_', serial)
        self.name = f'uvc_{role or "camera"}_{safe_serial}'
        self.label = f'{(role or "UVC").upper()} CAMERA - SERIAL {serial}'
        self.metadata = metadata if metadata is not None else {}
        self.frames_received = 0
        self.startup_timeout_ms = args.uvc_startup_timeout_ms
        self.metadata.update(kind='uvc', serial=serial, backend='dshow', role=role,
                             capture_opened=False, frames_received=0, read_attempts=0,
                             failed_reads=0, startup_timeout_ms=self.startup_timeout_ms)
        identity = resolve_serial(serial)
        self.metadata['device_identity'] = identity
        self.cap = cv2.VideoCapture(identity['index'], cv2.CAP_DSHOW)
        try:
            if not self.cap.isOpened():
                raise RuntimeError(f'UVC serial {serial} could not be opened')
            self.metadata['capture_opened'] = True
            current = resolve_serial(serial)
            if (current['index'] != identity['index']
                    or current['device_path'].casefold() != identity['device_path'].casefold()):
                raise RuntimeError('Camera device enumeration changed while opening; retry after USB connections stabilize')
            requested = {
                'width': (cv2.CAP_PROP_FRAME_WIDTH, args.width),
                'height': (cv2.CAP_PROP_FRAME_HEIGHT, args.height),
                'fps': (cv2.CAP_PROP_FPS, args.fps),
                'focus': (cv2.CAP_PROP_FOCUS, args.focus),
                'zoom': (cv2.CAP_PROP_ZOOM, args.zoom),
            }
            accepted = {name: bool(self.cap.set(flag, value)) for name, (flag, value) in requested.items()}
            accepted['fourcc'] = bool(self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')))
            # Persist configuration before warmup so a missing frame does not
            # erase the information needed to diagnose this capture attempt.
            self.metadata.update({
                'requested': {name: value for name, (_, value) in requested.items()},
                'requested_fourcc': 'MJPG',
                'set_return_values': accepted,
                'reported': {name: _finite(self.cap.get(flag)) for name, (flag, _) in requested.items()},
                'reported_fourcc': _fourcc(self.cap.get(cv2.CAP_PROP_FOURCC)),
                'property_note': 'Reported focus/zoom may be unsupported or driver-specific; compare images manually.',
            })
            self.metadata['capture_stage'] = 'configure'
            rejected = [name for name in ('width', 'height', 'fps', 'fourcc') if not accepted[name]]
            if rejected:
                raise RuntimeError(f'{self.name} capture configuration failed for {", ".join(rejected)}; '
                                   'see set_return_values and reported in the diagnostic report; '
                                   'no frame reads or startup retries were attempted')
            self.started_at_s = clock.monotonic()
            self.metadata['capture_stage'] = 'warmup'
            for _ in range(args.warmup_frames):
                self.read_bgr()
            self.metadata['capture_stage'] = 'ready'
        except BaseException as exc:
            self.metadata['initialization_error'] = f'{type(exc).__name__}: {exc}'
            self.cap.release()
            raise

    def read_bgr(self):
        first = self.frames_received == 0
        deadline = clock.monotonic() + self.startup_timeout_ms / 1000.0
        while True:
            self.metadata['read_attempts'] += 1
            ok, frame = self.cap.read()
            now = clock.monotonic()
            if ok and frame is not None:
                break
            self.metadata['failed_reads'] += 1
            # This budget only controls retries between returned reads. It
            # cannot cancel a native DirectShow read that blocks in the driver.
            remaining = deadline - now
            if not first or self.startup_timeout_ms == 0 or remaining <= 0:
                phase = 'before the first frame' if first else 'after capture had started'
                raise RuntimeError(f'{self.name} returned no frame {phase}; '
                                   f'received={self.frames_received}, '
                                   f'read_attempts={self.metadata["read_attempts"]}, '
                                   f'failed_reads={self.metadata["failed_reads"]}')
            time.sleep(min(.05, remaining))
            if clock.monotonic() >= deadline:
                raise RuntimeError(f'{self.name} returned no frame before the first frame; '
                                   f'startup retry budget {self.startup_timeout_ms} ms exhausted; '
                                   f'read_attempts={self.metadata["read_attempts"]}')
        self.frames_received += 1
        self.metadata['frames_received'] = self.frames_received
        if first:
            self.metadata['first_frame_after_start_ms'] = (now - self.started_at_s) * 1000
        self.metadata['actual_frame_shape'] = list(frame.shape)
        return frame

    def close(self):
        self.cap.release()


class RealSensePreview:
    def __init__(self, args, metadata=None):
        import pyrealsense2 as rs

        self.rs = rs
        devices = list(rs.context().query_devices())
        serials = [device.get_info(rs.camera_info.serial_number) for device in devices]
        print('Detected RealSense serials:', serials)
        self.metadata = metadata if metadata is not None else {}
        self.metadata.update(kind='realsense', detected_serials=serials, role=None)
        if args.serial:
            if args.serial not in serials:
                raise ValueError(f'Selected RealSense {args.serial} is not present')
            serial = args.serial
        elif len(serials) == 1:
            serial = serials[0]
        else:
            raise ValueError(f'Found {len(serials)} RealSense cameras; select --serial explicitly')
        safe_serial = re.sub(r'[^A-Za-z0-9_-]', '_', serial)
        self.name = f'realsense_serial_{safe_serial}'
        self.label = f'REALSENSE SERIAL {serial}'
        self.pipeline = rs.pipeline()
        self.started = False
        self.frames_received = 0
        self.startup_timeout_ms = args.realsense_startup_timeout_ms
        self.frame_timeout_ms = args.realsense_frame_timeout_ms
        self.metadata.update(serial=serial, focus=None, zoom=None,
                             startup_timeout_ms=self.startup_timeout_ms,
                             frame_timeout_ms=self.frame_timeout_ms,
                             frames_received=0,
                             requested={'width': args.width, 'height': args.height, 'fps': args.fps,
                                        'format': 'bgr8'},
                             property_note='This tool does not change RealSense focus/zoom settings.')
        device = devices[serials.index(serial)]
        info, info_errors = {}, {}
        for name in ('name', 'firmware_version', 'physical_port', 'usb_type_descriptor'):
            try:
                key = getattr(rs.camera_info, name, None)
                if key is not None and device.supports(key):
                    info[name] = str(device.get_info(key))
            except Exception as exc:
                info_errors[name] = str(exc)
        self.metadata.update(device_info=info, device_info_errors=info_errors)
        print('RealSense device info:', json.dumps(info, ensure_ascii=False))
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        try:
            profile = self.pipeline.start(config)
            self.started = True
            self.started_at_s = clock.monotonic()
            self.metadata['pipeline_started'] = True
            colour = profile.get_stream(rs.stream.color).as_video_stream_profile()
            self.metadata['reported'] = {'width': colour.width(), 'height': colour.height(), 'fps': colour.fps()}
            for _ in range(args.warmup_frames):
                self.read_bgr()
        except BaseException as exc:
            self.metadata['initialization_error'] = f'{type(exc).__name__}: {exc}'
            try:
                self.close()
            except Exception as cleanup_exc:
                self.metadata['cleanup_error'] = str(cleanup_exc)
            raise

    def read_bgr(self):
        import numpy as np

        first = self.frames_received == 0
        timeout_ms = self.startup_timeout_ms if first else self.frame_timeout_ms
        self.metadata['last_wait_timeout_ms'] = timeout_ms
        frame = self.pipeline.wait_for_frames(timeout_ms).get_color_frame()
        if not frame:
            raise RuntimeError('RealSense returned no colour frame')
        image = np.asanyarray(frame.get_data()).copy()
        self.frames_received += 1
        self.metadata['frames_received'] = self.frames_received
        if first:
            self.metadata['first_frame_after_start_ms'] = (clock.monotonic() - self.started_at_s) * 1000
        self.metadata['actual_frame_shape'] = list(image.shape)
        return image

    def close(self):
        if self.started:
            self.started = False
            self.pipeline.stop()


def main(argv=None) -> int:
    args = parse_args(argv)
    if sys.platform != 'win32':
        raise RuntimeError('Run camera_preview.py using Windows Python; the UVC backend is DirectShow')
    if args.list_devices:
        devices = enumerate_cameras()
        args.outdir.mkdir(parents=True, exist_ok=True)
        path = args.outdir / ('device_inventory_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')
                             + uuid.uuid4().hex[:6] + '.json')
        text = json.dumps({'devices': devices, 'camera_streams_opened': False}, ensure_ascii=False, indent=2)
        path.write_text(text + '\n', encoding='utf-8')
        print(text)
        print(f'Device identity report: {path}')
        return 0
    import cv2

    session = args.outdir.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:6])
    session.mkdir(parents=True, exist_ok=False)
    streams = []
    result = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'clock_info': clock.info(),
              'role_assignments': {role: serial for role, serial in
                                   (('left_camera', args.left_serial), ('right_camera', args.right_serial)) if serial},
              'cameras': [], 'error': None, 'cleanup_errors': [], 'stage': 'initializing'}

    def open_stream(record, factory):
        # Persist each device as soon as it is attempted. A later camera failure
        # must not erase the successful previews or the failed device identity.
        result['cameras'].append(record)
        record['status'] = 'opening'
        try:
            stream = factory(record)
            streams.append(stream)
            record['status'] = 'opened'
            first = _annotate(cv2, stream.read_bgr(), stream.label)
            path = session / f'{stream.name}.png'
            _save_png(cv2, path, first)
            record['snapshot'] = path.name
            record['status'] = 'previewing'
            print(json.dumps(record, indent=2, ensure_ascii=False))
            if not args.no_display:
                cv2.namedWindow(stream.name, cv2.WINDOW_NORMAL)
                cv2.imshow(stream.name, first)
                cv2.waitKey(1)
        except BaseException as exc:
            record['status'] = 'failed'
            record['error'] = f'{type(exc).__name__}: {exc}'
            raise

    try:
        for role, serial in (('left', args.left_serial), ('right', args.right_serial)):
            if serial:
                result['stage'] = f'opening {role} UVC serial {serial}'
                open_stream({'kind': 'uvc', 'serial': serial, 'role': role},
                            lambda record, serial=serial, role=role: UVCPreview(args, serial, cv2, record, role))
        if args.realsense:
            result['stage'] = 'opening RealSense'
            open_stream({'kind': 'realsense', 'requested_serial': args.serial},
                        lambda record: RealSensePreview(args, record))
        result['stage'] = 'previewing'
        deadline = clock.monotonic() + args.seconds
        while clock.monotonic() < deadline:
            for stream in streams:
                frame = stream.read_bgr()
                if not args.no_display:
                    cv2.imshow(stream.name, _annotate(cv2, frame, stream.label))
            if not args.no_display and cv2.waitKey(1) & 0xff in (ord('q'), 27):
                break
        print(f'Camera snapshots and metadata: {session}')
        print('Compare these serial-labelled views with the training videos. Configuration was not changed.')
        result['stage'] = 'completed'
    except BaseException as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        for stream in streams:
            try:
                stream.close()
            except Exception as exc:
                result['cleanup_errors'].append(f'{stream.name}: {exc}')
        if not args.no_display:
            try:
                cv2.destroyAllWindows()
            except Exception as exc:
                result['cleanup_errors'].append(f'preview windows: {exc}')
        (session / 'preview.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        print(f'Diagnostic report: {session / "preview.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
