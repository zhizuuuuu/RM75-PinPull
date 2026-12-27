#!/usr/bin/env python3
"""Compare UVC setup orders using an exact USB serial and metadata-only reports.

This opens one camera briefly, creates no windows, saves no images, and never
imports robot code. Native driver calls can block; --frames limits read count,
not the duration of an individual DirectShow call.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared import clock
from client.windows_cameras import resolve_serial


PROFILE = {'width': 1280, 'height': 720, 'fps': 30, 'fourcc': 'MJPG',
           'focus': 70.0, 'zoom': 140.0}
ORDERS = {
    'legacy': ('width', 'height', 'fps', 'focus', 'zoom', 'fourcc'),
    'fps-first': ('fps', 'width', 'height', 'fourcc', 'focus', 'zoom'),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', required=True, help='Exact USB camera serial; no index fallback')
    parser.add_argument('--order', required=True, choices=(*ORDERS, 'open-profile'))
    parser.add_argument('--frames', type=int, default=5, help='Maximum reads; stop at the first failed read')
    parser.add_argument('--outdir', type=Path, default=ROOT / 'reports' / 'uvc_setup')
    args = parser.parse_args(argv)
    if not args.serial.strip() or args.serial != args.serial.strip():
        parser.error('--serial must be nonempty and have no surrounding whitespace')
    if args.frames < 1:
        parser.error('--frames must be positive')
    return args


def _finite(value):
    return float(value) if math.isfinite(value) else None


def _readback(cap, cv2):
    code = _finite(cap.get(cv2.CAP_PROP_FOURCC))
    integer = int(code) if code is not None else 0
    return {
        'isOpened': bool(cap.isOpened()),
        'width': _finite(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': _finite(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': _finite(cap.get(cv2.CAP_PROP_FPS)),
        'fourcc': ''.join(chr((integer >> (8 * i)) & 255) for i in range(4)).rstrip('\x00'),
        'fourcc_numeric': code,
    }


def _check_capture(values, stage):
    if not values['isOpened']:
        raise RuntimeError(f'{stage}: DirectShow capture is not open')
    if any(values[key] is None or values[key] <= 0 for key in ('width', 'height')):
        raise RuntimeError(f'{stage}: invalid reported size '
                           f'{values["width"]} x {values["height"]}; stopped immediately')


def main(argv=None):
    args = parse_args(argv)
    args.outdir.mkdir(parents=True, exist_ok=True)
    safe_serial = re.sub(r'[^A-Za-z0-9_-]', '_', args.serial)
    name = (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')
            + f'{safe_serial}_{args.order}_{uuid.uuid4().hex[:6]}.json')
    path = args.outdir.resolve() / name
    started = clock.monotonic()
    report = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'clock_info': clock.info(),
        'serial': args.serial, 'order': args.order, 'requested': dict(PROFILE),
        'max_reads': args.frames, 'frames_received': 0,
        'images_saved': False, 'gui_opened': False, 'robot_accessed': False,
        'status': 'running', 'stage': 'initializing', 'steps': [], 'reads': [],
        'error': None, 'cleanup_error': None,
    }
    cap = None

    def save():
        # Persist each completed step as well, in case the next native call hangs.
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                        encoding='utf-8')

    def snapshot(stage, operation_started, *, setret=None, action=None, requested=None):
        values = _readback(cap, cv2)
        entry = {
            'stage': stage, 'elapsed_s': clock.monotonic() - started,
            'operation_duration_s': clock.monotonic() - operation_started,
            'setret': setret, 'action': action, 'requested': requested, 'readback': values,
        }
        report['steps'].append(entry)
        save()
        print(json.dumps(entry, ensure_ascii=False, allow_nan=False), flush=True)
        _check_capture(values, stage)
        return values

    try:
        save()
        if sys.platform != 'win32':
            raise RuntimeError('Run this diagnostic with Windows Python and the DirectShow backend')
        import cv2

        report['opencv_version'] = cv2.__version__
        report['stage'] = 'resolve_before_open'
        identity = resolve_serial(args.serial)
        report['identity_before_open'] = identity
        flags = {
            'width': cv2.CAP_PROP_FRAME_WIDTH, 'height': cv2.CAP_PROP_FRAME_HEIGHT,
            'fps': cv2.CAP_PROP_FPS, 'fourcc': cv2.CAP_PROP_FOURCC,
            'focus': cv2.CAP_PROP_FOCUS, 'zoom': cv2.CAP_PROP_ZOOM,
        }
        fourcc = cv2.VideoWriter_fourcc(*PROFILE['fourcc'])
        report['stage'] = 'open'
        save()
        operation_started = clock.monotonic()
        if args.order == 'open-profile':
            params = [flags['width'], PROFILE['width'], flags['height'], PROFILE['height'],
                      flags['fourcc'], fourcc]
            cap = cv2.VideoCapture(identity['index'], cv2.CAP_DSHOW, params)
            report['open_parameters'] = params
        else:
            cap = cv2.VideoCapture(identity['index'], cv2.CAP_DSHOW)
        snapshot('open', operation_started, action='open')

        report['stage'] = 'resolve_after_open'
        save()
        operation_started = clock.monotonic()
        current = resolve_serial(args.serial)
        report['identity_after_open'] = current
        values = snapshot('resolve_after_open', operation_started, action='identity_check')
        if (current['index'] != identity['index'] or
                current['device_path'].casefold() != identity['device_path'].casefold()):
            raise RuntimeError('Camera identity/order changed during open; stopped without changing settings')

        if args.order == 'open-profile':
            report['stage'] = 'verify_profile_fps_without_setter'
            fps = values['fps']
            if fps is None or not math.isclose(fps, PROFILE['fps'], rel_tol=0.0, abs_tol=.001):
                raise RuntimeError(f'open-profile reported FPS {fps}, expected 30 within 0.001; '
                                   'FPS setter was deliberately not called in this diagnostic mode')
            snapshot(report['stage'], clock.monotonic(), action='skip_fps_setter', requested=PROFILE['fps'])
            order = ('focus', 'zoom')
        else:
            order = ORDERS[args.order]

        for property_name in order:
            report['stage'] = f'set_{property_name}'
            save()
            operation_started = clock.monotonic()
            value = fourcc if property_name == 'fourcc' else PROFILE[property_name]
            accepted = bool(cap.set(flags[property_name], value))
            snapshot(report['stage'], operation_started, setret=accepted, action='set',
                     requested=PROFILE[property_name])
            if not accepted and property_name not in ('focus', 'zoom'):
                raise RuntimeError(f'{report["stage"]} returned false; no later setters or reads were attempted')

        report['stage'] = 'read_frames'
        save()
        for i in range(args.frames):
            operation_started = clock.monotonic()
            ok, frame = cap.read()
            valid = bool(ok and frame is not None and frame.size > 0)
            entry = {'attempt': i + 1, 'ok': bool(ok), 'valid_frame': valid,
                     'shape': list(frame.shape) if frame is not None else None,
                     'elapsed_s': clock.monotonic() - started,
                     'operation_duration_s': clock.monotonic() - operation_started}
            report['reads'].append(entry)
            if valid:
                report['frames_received'] += 1
            save()
            print(json.dumps(entry), flush=True)
            if not valid:
                raise RuntimeError(f'Frame read {i + 1} failed; no read retries were attempted')
            del frame
        report['status'] = 'passed'
        report['stage'] = 'complete'
    except (Exception, KeyboardInterrupt) as exc:
        report['status'] = 'failed'
        report['error'] = f'{type(exc).__name__}: {exc}'
        print(report['error'], file=sys.stderr, flush=True)
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception as exc:
                report['cleanup_error'] = f'{type(exc).__name__}: {exc}'
                report['status'] = 'failed'
        report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        report['elapsed_s'] = clock.monotonic() - started
        save()
        print(f'Diagnostic report: {path}', flush=True)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
