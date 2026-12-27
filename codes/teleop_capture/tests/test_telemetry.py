"""All SDK and socket interactions are simulated."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import telemetry as t

CFG = dict(ip="192.0.2.1", port=8080, push_port=8089, local_push_ip="192.0.2.2",
           feedback_hz=100, force_coordinate=0)


def packet():
    return NS(arm_ip=CFG["ip"].encode(), errCode=0, rm_plus_state=0, arm_current_status=0,
              err=NS(to_dict=lambda: dict(err_len=1, err=["0"])),
              joint_status=NS(joint_position=[1.]*7, joint_speed=[4]*7,
                              joint_en_flag=[True]*7, joint_err_code=[0]*7),
              plus_state_info=NS(sys_state=0, dof_state=[3]*6, dof_err=[0]*6,
                                 pos=[2]*6, speed=[6]*6, angle=[7]*6, current=[8]*6, force=[9]*6),
              force_sensor=NS(force=[3]*6, zero_force=[5]*6, coordinate=0))


class Fake:
    def __init__(self):
        self.before = dict(enable=False, custom_config={}, cycle=9, ip=CFG["local_push_ip"],
                           port=8089, force_coordinate=0)
        self.push = self.before
        self.sets = []
        self.closed = False

    def rm_create_robot_arm(self, ip, port):
        return NS(id=1)

    def rm_get_rm_plus_mode(self):
        return 0, 115200

    def rm_get_rm_plus_base_info(self):
        return 0, dict(manu="ZX", type=1, id=1, dof=1, sv="V1.154")

    def rm_get_realtime_push(self):
        return 0, self.push

    def rm_realtime_arm_state_call_back(self, cb):
        self.callback = cb

    def rm_set_realtime_push(self, cfg):
        self.sets.append(cfg)
        self.push = cfg
        return 0

    def rm_delete_robot_arm(self):
        self.closed = True
        return 0


class TestTelemetry(unittest.TestCase):
    def setUp(self):
        self.robot = Fake()
        sdk = NS(RoboticArm=lambda mode=None:self.robot, rm_thread_mode_e=NS(RM_TRIPLE_MODE_E=1),
                 rm_udp_custom_config_t=dict, rm_realtime_push_config_t=dict,
                 rm_realtime_arm_state_callback_ptr=lambda cb:cb)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.rec = t.Telemetry(CFG, self.folder)
        sock = patch.object(t.socket, "socket")
        self.sock = sock.start().return_value.__enter__.return_value
        self.addCleanup(sock.stop)
        module = patch.object(t.importlib, "import_module", return_value=sdk)
        module.start()
        self.addCleanup(module.stop)
        self.addCleanup(self.rec.close)

    def rows(self, name="feedback"):
        return [json.loads(s) for s in (self.folder/(name+".jsonl")).read_text().splitlines()]

    def test_capture_force_stop_and_flush(self):
        self.rec.connect()
        self.assertEqual(self.robot.push["cycle"], 2)
        pkt = packet()
        with patch.object(t.time, "perf_counter", side_effect=[10.,10.01]):
            self.robot.callback(pkt)
            pkt.plus_state_info.pos[0] = 40
            self.robot.callback(pkt)
        self.rec.latest()["state"][7] = 0
        self.rec.close()
        self.robot.callback(packet())
        a, b = self.rows()
        self.assertEqual(a["state"], [1]*7+[2]*6+[3]*6+[4]*7+[5]*6+[6]*6+[7]*6+[8]*6+[9]*6)
        self.assertEqual((b["state"][7], b["dof_state"], b["seq"]), (40,3,2))
        self.assertEqual(b, self.rec.latest())
        self.assertAlmostEqual(self.rec.summary()["observed_hz"], 100)
        self.assertEqual(self.rec.summary()["written_count"], 2)
        self.assertEqual(self.robot.sets[-1], self.robot.before)
        self.assertTrue(self.robot.closed)
        json.dumps(self.rec.summary())

    def test_errors_separate_no_zero_fill(self):
        self.rec.connect()
        self.robot.callback(packet())
        for key, value in (("pos", []), ("force", [float("nan")]*6), ("sys_state", 5)):
            p = packet()
            setattr(p.plus_state_info, key, value)
            self.robot.callback(p)
            self.assertIsNone(self.rec.latest())
        p = packet()
        p.joint_status.joint_err_code[4] = 23
        self.robot.callback(p)
        self.robot.callback(packet())
        self.rec.close()
        self.assertEqual([r["seq"] for r in self.rows()], [1,6])
        self.assertEqual(self.rec.summary()["invalid_count"], 4)
        self.assertEqual(self.rows("feedback_errors")[-1]["joint_errors"][4], 23)

    def test_concurrent_recorder_refused_and_sequential_allowed(self):
        self.rec.connect()
        with self.assertRaisesRegex(RuntimeError, "owns the SDK"):
            t.Telemetry(CFG, self.folder/"two").connect()
        self.rec.close()
        again = t.Telemetry(CFG, self.folder/"three")
        self.addCleanup(again.close)
        again.connect()
        self.robot.callback(packet())
        self.assertEqual(again.latest()["seq"], 1)
        self.assertIsNone(self.rec.latest())

    def test_read_error(self):
        self.robot.rm_get_realtime_push = lambda: (-2, dict(enable=False))
        with self.assertRaisesRegex(RuntimeError, "-2"):
            self.rec.connect()
        self.assertFalse(self.robot.sets)
        self.assertTrue(self.robot.closed)

    def test_lost_reply_after_apply_is_verified_without_resending(self):
        self.rec.connect()
        send=self.robot.rm_set_realtime_push
        def apply_without_reply(cfg):
            send(cfg)
            return -2
        self.robot.rm_set_realtime_push=apply_without_reply
        self.rec.close()
        self.assertEqual(len(self.robot.sets),2)
        self.assertEqual(self.rec.summary()["push_restore"],dict(set_return=-2,verified=True))
        self.assertEqual(json.loads((self.folder/"push_after.json").read_text()),self.robot.before)

    def test_lost_reply_without_apply_is_not_cleared(self):
        self.rec.connect()
        self.robot.rm_set_realtime_push=lambda cfg:-2
        with self.assertRaisesRegex(RuntimeError,"not confirmed"):
            self.rec.close()
        self.assertEqual(self.rec.summary()["push_restore"],dict(set_return=-2,verified=False))
        self.assertEqual(len(self.robot.sets),1)

    def test_lost_reply_and_failed_readback(self):
        self.rec.connect()
        def no_reply(cfg):
            self.robot.rm_get_realtime_push=lambda:(-2,{})
            return -2
        self.robot.rm_set_realtime_push=no_reply
        with self.assertRaisesRegex(RuntimeError,"-2"):
            self.rec.close()
        self.assertFalse(self.rec.summary()["push_restore"]["verified"])
        self.assertFalse((self.folder/"push_after.json").exists())

    def test_existing_stream(self):
        self.robot.push = dict(self.robot.before, enable=True)
        with self.assertRaisesRegex(RuntimeError, "Existing UDP"):
            self.rec.connect()
        self.assertFalse(self.robot.sets)
        self.assertTrue(self.robot.closed)

    def test_port_busy(self):
        self.sock.bind.side_effect = OSError("busy")
        with self.assertRaisesRegex(OSError, "busy"):
            self.rec.connect()
        self.assertFalse(self.robot.sets)

    def test_other_stream_during_close(self):
        self.rec.connect()
        self.robot.push = dict(self.robot.push, port=5777)
        with self.assertRaisesRegex(RuntimeError, "ownership"):
            self.rec.close()
        self.assertEqual(len(self.robot.sets), 1)
        self.assertTrue(self.robot.closed)


if __name__ == "__main__":
    unittest.main()
