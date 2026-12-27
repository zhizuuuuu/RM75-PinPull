"""Check acquisition lifecycle with no hardware or SDK imports."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import capture


@patch.object(capture, "SERIAL", "000000000001")
class Integration(TestCase):
    def test_missing_device_binding(self):
        for serial in ("", "0", "UNKNOWN", "x" * 12):
            with self.subTest(serial=serial), patch.object(capture, "SERIAL", serial):
                with self.assertRaisesRegex(ValueError, "D435"):
                    capture.configure({})

    def test_locked_wrist_does_not_modify_settings(self):
        cfg = capture.configure(capture.settings())
        self.assertEqual(cfg['cameras']['hand_camera']['serial'],capture.SERIAL)
        self.assertIsNone(capture.settings()['cameras']['hand_camera']['serial'])
        cfg['cameras']['hand_camera']['serial'] = "other"
        with self.assertRaises(ValueError):
            capture.configure(cfg)

    def test_side_warmup_recovers_from_one_empty_frame(self):
        cam = Mock()
        cam.read_rgb.side_effect = [RuntimeError("UVC camera returned no frame"), 1, 2, 3]
        with patch.object(capture, "_OpenCVCamera",return_value=cam) as op:
            reader = capture.SideReader(dict(warmup_frames=2))
        op.assert_called_once_with(dict(warmup_frames=0))
        self.assertEqual(reader.read_rgb(),3)
        self.assertEqual(len(reader.misses),1)
        reader.close()
        cam.close.assert_called_once()

    def test_side_does_not_substitute_on_resolution_error(self):
        cam = Mock()
        cam.read_rgb.side_effect = RuntimeError("unexpected resolution")
        with patch.object(capture, "_OpenCVCamera",return_value=cam):
            with self.assertRaises(RuntimeError):
                capture.SideReader(dict(warmup_frames=1))
        cam.close.assert_called_once()

    def test_no_implicit_access_or_clear_and_failed_camera_closes(self):
        with TemporaryDirectory() as out:
            feedback, rig = Mock(), Mock()
            feedback.summary.return_value = {"receiver":{"ready":True},"push_restore":{"verified":False}}
            rig.open.side_effect = RuntimeError("side unavailable")
            rig.snapshot.return_value = {"recorders":{}}
            session = capture.Capture(capture.PURPOSES[0], "左上", "待复看", root=Path(out),
                                      telemetry_cls=lambda *_:feedback,rig_cls=lambda *a,**kw:rig)
            self.assertFalse(session.request_clear(2))
            feedback.connect.assert_not_called()
            rig.open.assert_not_called()
            session.run(lambda *_:None)
            feedback.close.assert_called_once()
            rig.close.assert_called_once()
            feedback.clear_4105.assert_not_called()
            meta = json.loads(session.folder_file.read_text(encoding="utf-8"))
            self.assertTrue(meta["synthetic"])
            self.assertEqual(meta["status"],"incomplete")
            self.assertIn("上报恢复",str(meta["errors"]))
            self.assertIsNone(meta["start_s"])
            self.assertFalse(meta["eligible_for_rl"])

