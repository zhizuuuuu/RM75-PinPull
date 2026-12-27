"""Offline checks of camera selection and cleanup; never opens physical devices."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('camera_preview', ROOT / 'scripts' / 'camera_preview.py')
preview = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preview)


class PreviewTests(unittest.TestCase):
    @staticmethod
    def uvc_fixture():
        cv2 = MagicMock()
        cap = cv2.VideoCapture.return_value
        mjpg = int.from_bytes(b'MJPG', 'little')
        cv2.VideoWriter_fourcc.return_value = mjpg
        reported = {
            cv2.CAP_PROP_FRAME_WIDTH: 1280.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FOCUS: 70.0,
            cv2.CAP_PROP_ZOOM: 140.0,
            cv2.CAP_PROP_FOURCC: float(mjpg),
        }
        cap.get.side_effect = reported.__getitem__
        return cv2, cap, {'index': 1, 'device_path': 'left-camera-path'}

    @staticmethod
    def uvc_clock():
        clock = types.SimpleNamespace(now=100.0, waits=[])

        def sleep(seconds):
            if seconds <= 0:
                raise AssertionError('Startup retry must use a positive bounded delay')
            clock.waits.append(seconds)
            clock.now += seconds

        clock.monotonic = lambda: clock.now
        clock.sleep = sleep
        return clock

    def test_uvc_startup_timeout_is_opt_in_and_bounded(self):
        args = preview.parse_args(['--left-serial', 'SN1'])
        self.assertEqual(args.uvc_startup_timeout_ms, 0)
        for value in ('0', '1', '60000'):
            args = preview.parse_args(['--left-serial', 'SN1', '--uvc-startup-timeout-ms', value])
            self.assertEqual(args.uvc_startup_timeout_ms, int(value))
        for value in ('-1', '60001', 'nan', '1.5'):
            with self.assertRaises(SystemExit):
                preview.parse_args(['--left-serial', 'SN1', '--uvc-startup-timeout-ms', value])

    def test_uvc_default_first_read_failure_does_not_retry(self):
        cv2, cap, identity = self.uvc_fixture()
        cap.read.return_value = (False, None)
        record = {}
        args = preview.parse_args(['--left-serial', 'SN1', '--warmup-frames', '1'])
        with patch.object(preview, 'resolve_serial', return_value=identity), \
             patch.object(preview.time, 'sleep') as sleep:
            with self.assertRaisesRegex(RuntimeError, 'returned no frame'):
                preview.UVCPreview(args, args.left_serial, cv2, record, 'left')
        cap.read.assert_called_once()
        cap.release.assert_called_once()
        sleep.assert_not_called()
        self.assertEqual(record['read_attempts'], 1)
        self.assertEqual(record['frames_received'], 0)
        self.assertEqual(record['failed_reads'], 1)

    def test_uvc_first_frame_can_recover_within_explicit_budget(self):
        cv2, cap, identity = self.uvc_fixture()
        frame = np.zeros((720, 1280, 3), np.uint8)
        # A successful return with no image is also an unusable startup read.
        cap.read.side_effect = [(False, None), (True, None), (True, frame)]
        clock = self.uvc_clock()
        args = preview.parse_args(['--left-serial', 'SN1', '--warmup-frames', '1',
                                   '--uvc-startup-timeout-ms', '500'])
        with patch.object(preview, 'resolve_serial', return_value=identity), \
             patch.object(preview.clock, 'monotonic', side_effect=clock.monotonic), \
             patch.object(preview.time, 'sleep', side_effect=clock.sleep):
            camera = preview.UVCPreview(args, args.left_serial, cv2, role='left')
        try:
            self.assertEqual(camera.frames_received, 1)
            self.assertEqual(camera.metadata['frames_received'], 1)
            self.assertEqual(camera.metadata['read_attempts'], 3)
            self.assertEqual(camera.metadata['failed_reads'], 2)
            self.assertEqual(len(clock.waits), 2)
            self.assertLessEqual(sum(clock.waits), .5)
            self.assertGreater(camera.metadata['first_frame_after_start_ms'], 0)
            self.assertEqual(camera.metadata['actual_frame_shape'], [720, 1280, 3])
            self.assertEqual(camera.metadata['requested']['fps'], 30)
        finally:
            camera.close()
        cap.release.assert_called_once()

    def test_uvc_startup_expiry_releases_and_preserves_requested_profile(self):
        cv2, cap, identity = self.uvc_fixture()
        cap.read.return_value = (False, None)
        clock = self.uvc_clock()
        record = {}
        args = preview.parse_args(['--left-serial', 'SN1', '--warmup-frames', '1',
                                   '--uvc-startup-timeout-ms', '100'])
        with patch.object(preview, 'resolve_serial', return_value=identity), \
             patch.object(preview.clock, 'monotonic', side_effect=clock.monotonic), \
             patch.object(preview.time, 'sleep', side_effect=clock.sleep):
            with self.assertRaisesRegex(RuntimeError, 'returned no frame'):
                preview.UVCPreview(args, args.left_serial, cv2, record, 'left')
        cap.release.assert_called_once()
        self.assertGreaterEqual(cap.read.call_count, 2)
        self.assertLessEqual(cap.read.call_count, 4)
        self.assertAlmostEqual(sum(clock.waits), .1)
        self.assertEqual(record['read_attempts'], cap.read.call_count)
        self.assertEqual(record['failed_reads'], cap.read.call_count)
        self.assertEqual(record['frames_received'], 0)
        self.assertTrue(record['capture_opened'])
        self.assertEqual(record['startup_timeout_ms'], 100)
        self.assertEqual(record['requested'], {'width': 1280, 'height': 720, 'fps': 30,
                                               'focus': 70.0, 'zoom': 140.0})
        self.assertTrue(record['set_return_values']['fourcc'])
        self.assertEqual(record['reported_fourcc'], 'MJPG')
        self.assertEqual(record['reported']['width'], 1280.0)

    def test_uvc_failure_after_first_frame_does_not_use_startup_retry(self):
        cv2, cap, identity = self.uvc_fixture()
        frame = np.zeros((720, 1280, 3), np.uint8)
        cap.read.side_effect = [(True, frame), (False, None)]
        args = preview.parse_args(['--left-serial', 'SN1', '--warmup-frames', '1',
                                   '--uvc-startup-timeout-ms', '10000'])
        with patch.object(preview, 'resolve_serial', return_value=identity), \
             patch.object(preview.time, 'sleep') as sleep:
            camera = preview.UVCPreview(args, args.left_serial, cv2, role='left')
            try:
                with self.assertRaisesRegex(RuntimeError, 'returned no frame'):
                    camera.read_bgr()
                sleep.assert_not_called()
                self.assertEqual(cap.read.call_count, 2)
                self.assertEqual(camera.metadata['frames_received'], 1)
                self.assertEqual(camera.metadata['failed_reads'], 1)
            finally:
                camera.close()
        cap.release.assert_called_once()

    def test_selection_requires_serials_and_rejects_old_indices(self):
        with self.assertRaises(SystemExit):
            preview.parse_args([])
        with self.assertRaises(SystemExit):
            preview.parse_args(['--indices', '1', '1'])
        with self.assertRaises(SystemExit):
            preview.parse_args(['--left-serial','SN1','--right-serial','sn1'])
        args = preview.parse_args(['--left-serial','SN00000000001','--right-serial','SN00000000002','--realsense'])
        self.assertEqual(args.left_serial, 'SN00000000001')
        self.assertEqual(args.right_serial, 'SN00000000002')
        self.assertTrue(args.realsense)

    def test_uvc_open_failure_releases_capture(self):
        cv2 = MagicMock()
        cv2.VideoCapture.return_value.isOpened.return_value = False
        args = preview.parse_args(['--left-serial', 'SN00000000001'])
        with patch.object(preview, 'resolve_serial', return_value={'index':7,'device_path':'path-left'}):
            with self.assertRaisesRegex(RuntimeError, 'could not be opened'):
                preview.UVCPreview(args, args.left_serial, cv2, role='left')
        cv2.VideoCapture.return_value.release.assert_called_once()

    def test_rejected_fps_stops_before_read_retries_and_preserves_failure(self):
        cv2, cap, identity = self.uvc_fixture()
        cap.set.side_effect = lambda flag, value: flag != cv2.CAP_PROP_FPS
        args = preview.parse_args(['--left-serial', 'SN1', '--uvc-startup-timeout-ms', '10000'])
        record = {}
        with patch.object(preview, 'resolve_serial', return_value=identity):
            with self.assertRaisesRegex(RuntimeError, 'capture configuration failed for fps'):
                preview.UVCPreview(args, args.left_serial, cv2, record, 'left')
        cap.read.assert_not_called()
        cap.release.assert_called_once()
        self.assertFalse(record['set_return_values']['fps'])
        self.assertEqual(record['capture_stage'], 'configure')
        self.assertEqual(record['read_attempts'], 0)
        self.assertEqual(record['requested']['fps'], 30)

    def test_preview_displays_explicit_role_and_serial(self):
        cv2 = MagicMock()
        cap = cv2.VideoCapture.return_value
        cap.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
        cap.get.return_value = 0
        args = preview.parse_args(['--right-serial', 'SN00000000002', '--warmup-frames', '0'])
        with patch.object(preview, 'resolve_serial', return_value={'index':7,'device_path':'path-right'}):
            camera = preview.UVCPreview(args, args.right_serial, cv2, role='right')
        try:
            self.assertEqual(camera.metadata['serial'], 'SN00000000002')
            self.assertEqual(camera.metadata['role'], 'right')
            self.assertIn('SERIAL SN00000000002', camera.label)
            cv2.VideoCapture.assert_called_once_with(7, cv2.CAP_DSHOW)
        finally:
            camera.close()

    def test_invalid_preview_duration_rejected(self):
        for value in ('nan', 'inf', '-1'):
            with self.assertRaises(SystemExit):
                preview.parse_args(['--left-serial', 'SN00000000001', '--seconds', value])

    def test_serial_not_found_never_falls_back_to_an_index(self):
        cv2 = MagicMock()
        args = preview.parse_args(['--left-serial', 'missing'])
        with patch.object(preview, 'resolve_serial', side_effect=ValueError('serial not found')):
            with self.assertRaisesRegex(ValueError, 'serial not found'):
                preview.UVCPreview(args, args.left_serial, cv2, role='left')
        cv2.VideoCapture.assert_not_called()

    def test_topology_change_releases_opened_device(self):
        cv2 = MagicMock()
        args = preview.parse_args(['--left-serial', 'SN1'])
        with patch.object(preview, 'resolve_serial', side_effect=[{'index':1,'device_path':'left'},
                                                               {'index':2,'device_path':'left'}]):
            with self.assertRaisesRegex(RuntimeError, 'enumeration changed'):
                preview.UVCPreview(args, args.left_serial, cv2, role='left')
        cv2.VideoCapture.return_value.release.assert_called_once()

    def test_realsense_timeout_options_are_bounded_and_keep_existing_defaults(self):
        args = preview.parse_args(['--realsense'])
        self.assertEqual(args.realsense_startup_timeout_ms, 2000)
        self.assertEqual(args.realsense_frame_timeout_ms, 2000)
        for flag in ('--realsense-startup-timeout-ms', '--realsense-frame-timeout-ms'):
            for value in ('0', '-1', '60001', 'nan'):
                with self.assertRaises(SystemExit):
                    preview.parse_args(['--realsense', flag, value])

    @staticmethod
    def realsense_module():
        module = MagicMock()
        fields = ('serial_number', 'name', 'firmware_version', 'physical_port', 'usb_type_descriptor')
        module.camera_info = types.SimpleNamespace(**{key: key for key in fields})
        device = MagicMock()
        info = dict(zip(fields, ('000000000001', 'mock RealSense', 'test', 'test USB port', '3.2')))
        device.get_info.side_effect = lambda key: info[key]
        device.supports.side_effect = lambda key: key in info
        module.context.return_value.query_devices.return_value = [device]
        pipeline = module.pipeline.return_value
        profile = pipeline.start.return_value.get_stream.return_value.as_video_stream_profile.return_value
        profile.width.return_value = 1280
        profile.height.return_value = 720
        profile.fps.return_value = 30
        pipeline.wait_for_frames.return_value.get_color_frame.return_value.get_data.return_value = np.zeros((720,1280,3), np.uint8)
        return module, pipeline

    def test_only_first_realsense_frame_uses_startup_override(self):
        module, pipeline = self.realsense_module()
        args = preview.parse_args(['--realsense', '--serial', '000000000001', '--warmup-frames', '2',
                                   '--realsense-startup-timeout-ms', '10000'])
        with patch.dict(sys.modules, {'pyrealsense2': module}):
            camera = preview.RealSensePreview(args)
            camera.read_bgr()
            camera.close()
        self.assertEqual([call.args[0] for call in pipeline.wait_for_frames.call_args_list], [10000,2000,2000])
        self.assertEqual(camera.metadata['frames_received'], 3)
        self.assertEqual(camera.metadata['device_info']['usb_type_descriptor'], '3.2')
        self.assertIsNone(camera.metadata['role'])
        pipeline.stop.assert_called_once()

    def test_realsense_initialization_failure_preserves_device_information(self):
        module, pipeline = self.realsense_module()
        pipeline.wait_for_frames.side_effect = RuntimeError("Frame didn't arrive within 10000")
        record = {}
        with patch.dict(sys.modules, {'pyrealsense2': module}):
            with self.assertRaisesRegex(RuntimeError, '10000'):
                preview.RealSensePreview(preview.parse_args(['--realsense', '--realsense-startup-timeout-ms', '10000']), record)
        self.assertEqual(record['serial'], '000000000001')
        self.assertTrue(record['pipeline_started'])
        self.assertEqual(record['frames_received'], 0)
        self.assertIn('10000', record['initialization_error'])
        pipeline.stop.assert_called_once()

    def test_later_device_failure_keeps_uvc_snapshots_and_releases_streams(self):
        cv2 = MagicMock()
        cv2.imencode.return_value = (True, np.array([1,2,3], dtype=np.uint8))
        created = []
        def uvc(args, serial, cv, metadata, role):
            metadata.update(kind='uvc', serial=serial, role=role)
            stream = types.SimpleNamespace(name=f'uvc_{serial}', label=f'serial {serial}',
                 metadata=metadata, read_bgr=lambda: np.zeros((3,3,3),np.uint8), close=MagicMock())
            created.append(stream)
            return stream
        def realsense(args, metadata):
            metadata['serial'] = '000000000001'
            raise RuntimeError('first frame timed out')
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(sys.modules, {'cv2': cv2}), patch.object(preview.sys, 'platform', 'win32'), \
                 patch.object(preview, 'UVCPreview', side_effect=uvc), patch.object(preview, 'RealSensePreview', side_effect=realsense):
                with self.assertRaisesRegex(RuntimeError, 'first frame timed out'):
                    preview.main(['--left-serial','SN00000000001','--right-serial','SN00000000002',
                                  '--realsense','--no-display','--outdir',directory])
            report_path = next(Path(directory).rglob('preview.json'))
            report = json.loads(report_path.read_text())
            self.assertEqual(len(report['cameras']), 3)
            self.assertEqual(report['cameras'][2]['status'], 'failed')
            self.assertEqual(report['cameras'][2]['serial'], '000000000001')
            self.assertEqual(len(list(report_path.parent.glob('*.png'))), 2)
            for stream in created: stream.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
