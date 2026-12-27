"""Reproduce SDK keeping a UDP socket until process exit, without any device."""
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from feedback_worker import FeedbackWorker, verify_port_released

def occupy(port):
    sock=socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if hasattr(socket,"SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE,1)
    try:
        sock.bind(("127.0.0.1",port))
    except BaseException:
        sock.close()
        raise
    return sock

_kept=[]
class Sticky:
    def __init__(self,cfg,root):
        self.cfg=cfg
        self.root=root
        self.i=0
    def connect(self):
        # Deliberately retain native resource after normal close, as in real SDK.
        s=occupy(self.cfg["push_port"])
        _kept.append(s)
    def latest(self):
        self.i+=1
        return dict(time_s=time.perf_counter(),seq=self.i,state=[self.i]*56,
                    system=0,online_code=0,dof_state=2,dof_error=0)
    def summary(self):
        return dict(pid=os.getpid(),valid_count=self.i)
    def close(self):
        if self.cfg.get("close_error"):
            raise RuntimeError("simulated cleanup error")
        (self.root/str(os.getpid())).write_text("closed")

class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        with occupy(0) as s:self.port=s.getsockname()[1]
    def worker(self,**kwargs):
        worker=FeedbackWorker(dict(push_port=self.port,**kwargs),self.root,factory=Sticky)
        self.addCleanup(worker.close)
        return worker
    def test_same_window_two_rounds_sticky_socket(self):
        for i in range(2):
            w=self.worker()
            w.connect()
            self.assertNotEqual(w.summary()["pid"],os.getpid())
            self.assertEqual(w.latest()["seq"],1)
            with self.assertRaises(OSError):verify_port_released(self.port)
            w.close()
            self.assertTrue(w.summary()["receiver"]["port_released"])
            self.assertEqual(w.summary()["receiver"]["exit_code"],0)
            self.assertTrue(w.summary()["receiver"]["closed_ack"])
            self.assertTrue(w.summary()["receiver"]["joined"])
            self.assertTrue((self.root/str(w.summary()["pid"])).is_file())
            verify_port_released(self.port)
    def test_no_stealing_other_owners(self):
        with occupy(self.port):
            w=self.worker()
            with self.assertRaises(RuntimeError):w.connect()
            w.close()
            self.assertTrue(w.summary()["receiver"]["joined"])
            with self.assertRaises(OSError):verify_port_released(self.port)
    def test_cleanup_error_visible(self):
        w=self.worker(close_error=True)
        w.connect()
        with self.assertRaisesRegex(RuntimeError,"simulated cleanup error"):w.close()
        self.assertTrue(w.summary()["receiver"]["joined"])
        verify_port_released(self.port)

if __name__=="__main__":unittest.main()
