"""File-only RGB-D tests. The fake video writer never opens an input device."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import depth_store as store
else:
    import depth_store as store


class MockCodec:
    """Exercise release, blocking write and failures on the real recorder thread."""
    def __init__(self):
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.resume.set()
        self.frames = []
        self.error = None
        self.releases = 0
        self.module = SimpleNamespace(VideoWriter=self.open, VideoWriter_fourcc=lambda *c: "".join(c),
                                      COLOR_RGB2BGR=1,cvtColor=lambda rgb,mode:rgb[:,:,::-1].copy())

    def open(self,path,codec,fps,wh):
        self.path,self.codec,self.fps,self.wh = Path(path),codec,fps,wh
        return self

    def isOpened(self):
        return self.error!="opening"

    def write(self,bgr):
        self.entered.set()
        if not self.resume.wait(2):
            raise TimeoutError("test codec wait expired")
        if self.error=="write":
            raise OSError("simulated full disk")
        self.frames.append(bgr)

    def release(self):
        self.releases += 1
        if self.error=="release":
            raise OSError("simulated flush failure")
        self.path.write_bytes(b"mock-video")


def stamp(i):
    return dict(color=7+i,depth=10+i,color_ms=10.+33*i,depth_ms=12.+33*i,
                color_domain="system_time",depth_domain="system_time",host_received_s=100.012345678912+i/30)


def wait_for(condition):
    end = time.monotonic()+2
    while not condition():
        if time.monotonic()>end:
            raise AssertionError("worker not ready")
        time.sleep(.005)


class TestStore(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)/"video"
        self.codec = MockCodec()
        p = patch.dict(sys.modules,cv2=self.codec.module)
        p.start()
        self.addCleanup(p.stop)
        self.rec = store.WristRecorder(self.dir,100,queue_size=1)
        self.addCleanup(self.rec.close)
        self.addCleanup(self.codec.resume.set)
        self.profile = dict(color=dict(wh=[6,4]),depth=dict(wh=[3,2]),fps=30,serial="test")
        self.rgb = np.arange(72,dtype=np.uint8).reshape(4,6,3)[:,:,::-1]
        self.native = np.array([[0,1,2],[128,32768,65535]],dtype=np.uint16)
        self.aligned = np.repeat(np.repeat(self.native,2,axis=0),2,axis=1)

    def rows(self,name="depth_frames.csv"):
        with (self.dir/name).open(encoding="utf-8",newline="") as f:
            return list(csv.DictReader(f))

    def submit(self,i):
        return self.rec.submit(self.rgb,self.native,self.aligned,stamp(i))

    def two(self):
        self.rec.start(self.profile)
        self.assertTrue(self.submit(0))
        self.assertTrue(self.codec.entered.wait(1))
        self.assertTrue(self.submit(1))
        self.assertIsNone(self.rec.close().error)
        return self.rows()

    def test_independent_copy_clock_order_queue_drop_and_close(self):
        self.codec.resume.clear()
        self.rec.start(self.profile)
        src = [a.copy() for a in (self.rgb,self.native,self.aligned)]
        info = stamp(0)
        self.assertTrue(self.rec.submit(self.rgb,self.native,self.aligned,info))
        self.assertTrue(self.codec.entered.wait(1))
        self.assertTrue(self.submit(1))
        self.assertFalse(self.submit(2))
        self.rgb.fill(3)
        self.native.fill(0)
        self.aligned.fill(0)
        info["depth"] = 0
        self.codec.resume.set()
        wait_for(lambda:self.rec.stats().recorded_frames==2)
        self.assertTrue(self.submit(3))
        stats = self.rec.close()
        self.assertEqual(stats,store.VideoRecorderStats("hand_camera",4,3,1,None))
        self.assertIs(self.rec.close(),stats)
        self.assertIs(self.rec.stats(),stats)
        self.assertFalse(self.submit(4))
        self.assertEqual(self.codec.releases,1)
        self.assertEqual(self.codec.wh,(6,4))
        self.assertEqual(json.loads((self.dir/"depth_profile.json").read_text()),self.profile)
        report = json.loads((self.dir/"hand_camera_recording.json").read_text())
        self.assertTrue(report["encoder_thread_stopped"])
        self.assertEqual(report["dropped_frames"],1)
        self.assertEqual(report["pipeline"]["queue_full_frames"],1)
        self.assertEqual(report["pipeline"]["other_unconfirmed_frames"],0)
        dropped, = self.rows("hand_camera_drops.csv")
        self.assertEqual(dropped["reason"],"queue_full")
        self.assertEqual(int(dropped["first_capture_index"]),2)
        self.assertEqual(float(dropped["first_received_s"]),stamp(2)["host_received_s"])
        depths = self.rows()
        video = self.rows("hand_camera_frames.csv")
        self.assertIsNone(store.validate_index(self.dir,depths))
        self.assertEqual([int(r["capture_index"]) for r in depths],[0,1,3])
        self.assertEqual(len(video),3)
        for i in (2,0,1):
            d,v = depths[i],video[i]
            j = [0,1,3][i]
            self.assertEqual(d["video_frame_index"],str(i))
            self.assertEqual(float(d["host_received_s"]),stamp(j)["host_received_s"])
            self.assertEqual(d["host_received_s"],v["monotonic_time_s"])
            self.assertEqual(d["depth"],str(stamp(j)["depth"]))
            self.assertEqual(float(d["aligned_valid_fraction"]),0. if i==2 else 5/6)
            rgb,native,aligned = (self.rgb,self.native,self.aligned) if i==2 else src
            np.testing.assert_array_equal(self.codec.frames[i],rgb[:,:,::-1])
            for expected,read in zip((native,aligned),store.read_depth(self.dir,d)):
                self.assertEqual(read.dtype,np.uint16)
                np.testing.assert_array_equal(read,expected)

    def test_independent_blocks_and_truncated_tail(self):
        rows = self.two()
        path = self.dir/"depth.bin"
        data = path.read_bytes()
        path.write_bytes(data[:-1])
        with self.assertRaises(ValueError):
            store.validate_index(self.dir,rows)
        with self.assertRaises(ValueError):
            store.read_depth(self.dir,rows[1])
        np.testing.assert_array_equal(store.read_depth(self.dir,rows[0])[1],self.aligned)
        buf = bytearray(data)
        buf[int(rows[0]["length"])-1] ^= 1
        path.write_bytes(buf)
        store.validate_index(self.dir,rows)
        with self.assertRaisesRegex(ValueError,"corrupt"):
            store.read_depth(self.dir,rows[0])
        np.testing.assert_array_equal(store.read_depth(self.dir,rows[1])[0],self.native)

    def test_reject_wrong_index_sizes_and_pair(self):
        a,b = self.two()
        for changed in (dict(offset="1"),dict(length="0"),dict(video_frame_index="3"),
                        dict(native_h="600000000"),dict(aligned_w="100"),dict(crc32="-1")):
            with self.assertRaises(ValueError):
                store.validate_index(self.dir,[a,{**b,**changed}])
        for changed in (dict(host_received_s="99"),dict(color="77"),dict(depth="8"),
                        dict(aligned_valid_fraction="0"),dict(crc32="0")):
            with self.assertRaises(ValueError):
                store.read_depth(self.dir,{**a,**changed})

    def test_bad_input_and_no_overwrite(self):
        with self.assertRaises(RuntimeError):
            self.submit(0)
        self.rec.start(self.profile)
        for n,a,t in ((self.native.astype(float),self.aligned,stamp(1)),
                      (self.native,self.aligned[:1],stamp(1)),(self.native,self.aligned,{}),
                      (self.native,self.aligned,dict(stamp(1),host_received_s=float("inf")))):
            with self.assertRaises(ValueError):
                self.rec.submit(self.rgb,n,a,t)
        self.assertEqual(self.rec.close().captured_frames,0)
        other = store.WristRecorder(self.dir,100)
        with self.assertRaises(FileExistsError):
            other.start(self.profile)
        self.assertIn("FileExistsError",other.close().error)

    def test_async_write_failure_latched_and_raised(self):
        self.codec.error = "write"
        self.rec.start(self.profile)
        self.submit(0)
        wait_for(lambda:self.rec.stats().error)
        with self.assertRaisesRegex(RuntimeError,"encoder failed"):
            self.submit(1)
        stats = self.rec.close()
        self.assertEqual(stats.dropped_frames,1)
        self.assertIn("full disk",stats.error)
        meta = json.loads((self.dir/"hand_camera_recording.json").read_text())
        self.assertEqual(meta["error"],stats.error)
        self.assertTrue(meta["encoder_thread_stopped"])

    def test_failure_only_on_release(self):
        self.codec.error = "release"
        self.rec.start(self.profile)
        self.submit(0)
        stats = self.rec.close()
        self.assertIn("flush failure",stats.error)
        self.assertEqual(stats,self.rec.close())
        self.assertEqual(self.codec.releases,1)

    def test_out_of_order_compression_preserves_pairs_and_bounds(self):
        first_entered, resume, second_done = (threading.Event() for _ in range(3))
        compress = store._compress
        def reorder(native,aligned):
            if native[0,0] == 0:
                first_entered.set()
                if not resume.wait(2):
                    raise TimeoutError("first pair stalled")
            result = compress(native,aligned)
            if native[0,0] != 0:
                second_done.set()
            return result
        self.rec.start(self.profile)
        with patch.object(store,"_compress",reorder):
            try:
                self.assertTrue(self.submit(0))
                self.assertTrue(first_entered.wait(1))
                wait_for(self.rec._queue.empty)
                self.native[0,0] = 23
                self.aligned[0,0] = 24
                self.rgb.fill(77)
                self.assertTrue(self.submit(1))
                self.assertTrue(second_done.wait(1))
                self.assertFalse(self.codec.entered.is_set())
                # The completed second job remains charged to the bounded
                # queue until its RGB and depths can both be written.
                for i in range(2,20):
                    self.assertFalse(self.submit(i))
            finally:
                resume.set()
        stats = self.rec.close()
        self.assertEqual(stats,store.VideoRecorderStats("hand_camera",20,2,18,None))
        gaps = self.rows("hand_camera_drops.csv")
        self.assertEqual(len(gaps),1)
        self.assertEqual((gaps[0]["first_capture_index"],gaps[0]["last_capture_index"],
                          gaps[0]["count"]),("2","19","18"))
        self.assertEqual(float(gaps[0]["last_received_s"]),stamp(19)["host_received_s"])
        for i, row in enumerate(self.rows()):
            self.assertEqual(int(row["color"]),7+i)
            a,b = store.read_depth(self.dir,row)
            self.assertEqual((a[0,0],b[0,0]),((0,0),(23,24))[i])
            self.assertEqual(bool(np.all(self.codec.frames[i]==77)),bool(i))

    def test_depth_failure_latched_without_orphan_rgb(self):
        self.rec.start(self.profile)
        with patch.object(store,"_compress",side_effect=OSError("test compression error")):
            self.assertTrue(self.submit(0))
            wait_for(lambda:self.rec.stats().error)
        stats = self.rec.close()
        self.assertIn("test compression error",stats.error)
        self.assertFalse(self.codec.frames)
        self.assertFalse(self.rows())
        report = json.loads(self.rec.metadata_path.read_text())
        self.assertTrue(report["encoder_thread_stopped"])
        self.assertEqual(report["pipeline"]["queue_full_frames"],0)
        self.assertEqual(report["pipeline"]["other_unconfirmed_frames"],1)
        self.assertTrue(self.rec._queue.empty())
        self.assertFalse(any(t.is_alive() for t in self.rec._pool._threads))

    def test_timeout_remains_failure_after_delayed_compression(self):
        entered, resume = threading.Event(), threading.Event()
        compress = store._compress
        def stall(native,aligned):
            entered.set()
            if not resume.wait(2):
                raise TimeoutError("stalled")
            return compress(native,aligned)
        self.rec.start(self.profile)
        with patch.object(store,"_compress",stall):
            try:
                self.assertTrue(self.submit(0))
                self.assertTrue(entered.wait(1))
                stats = self.rec.close(timeout_s=.001)
                self.assertIn("TimeoutError",stats.error)
                self.assertFalse(json.loads(self.rec.metadata_path.read_text())["encoder_thread_stopped"])
            finally:
                resume.set()
                self.rec._thread.join(2)
        self.assertFalse(self.rec._thread.is_alive())
        self.assertFalse(self.codec.frames)
        self.assertEqual(self.rec.close(),stats)


if __name__ == "__main__":
    unittest.main()
