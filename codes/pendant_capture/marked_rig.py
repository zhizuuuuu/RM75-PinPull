"""Three live previews. Only frames received in the marked window enter writers."""
from __future__ import annotations

import math
import threading

from capture import RGBDRig, LatestFrameCapture, WristRecorder, AsyncVideoRecorder
from client.video_recorder import VideoRecorderStats


def _timestamp(value):
    if type(value) not in (int,float) or not math.isfinite(value) or value < 0:
        raise ValueError("采集时刻无效")
    return value


class _Gate:
    """Camera-owned endpoint. Never retain the submitted arrays during preview."""
    def __init__(self, rig, name):
        self.rig, self.name = rig,name
        self.profile = self.writer = None
        self.closed = False
        self.preview = self.late = 0
        self.first = self.last = None

    def start(self, profile):
        # WristCapture supplies static metadata synchronously at open.
        if self.closed or self.profile is not None:
            raise RuntimeError("腕部记录器已关闭或重复启动")
        self.profile = profile

    def submit(self, *args):
        stamp = _timestamp(args[-1]['host_received_s'] if self.name=='hand_camera' else args[-1])
        with self.rig._mark_lock:
            start,end = self.rig._start,self.rig._end
            if self.closed or self.rig._closing:
                return False
            if start is None or stamp < start:
                self.preview += 1
                return False
            if end is not None and stamp > end:
                self.late += 1
                return False
            writer = self.writer
        # Only this camera thread submits and drains its writer. Never hold
        # the cross-camera lock during copying, encoding, or shutdown.
        ok = writer.submit(*args)
        if ok:
            with self.rig._mark_lock:
                if self.first is None:
                    self.first = stamp
                self.last = stamp
        return ok

    def stats(self):
        writer = self.writer
        return writer.stats() if writer else VideoRecorderStats(self.name,0,0,0,None)

    def close(self):
        with self.rig._mark_lock:
            if self.closed:
                return
            self.closed = True
            writer = self.writer
        if writer is not None:
            return writer.close()


class MarkedRig(RGBDRig):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._mark_lock = threading.Lock()
        self._start = self._end = None
        self._preparing = self._prepared = self._closing = self._closed = False
        self._failure = None

    def open(self):
        if self.recorders or self._closing or not self.recording_dir:
            raise RuntimeError("每次采集须使用独立目录与设备实例")
        self._resolve()
        try:
            for name in ('hand_camera','left_camera','right_camera'):
                cfg = self.config[name]
                gate = self.recorders[name] = _Gate(self,name)
                if name=='hand_camera':
                    device = self.wrist = self._open_wrist(cfg,gate)
                else:
                    side = self.sides[name] = self._open_side(name,cfg)
                    try:
                        device = LatestFrameCapture(side,name,recorder=gate)
                    except BaseException:
                        side.close()
                        raise
                self._cameras[cfg['observation_key']] = device
        except BaseException as exc:
            self._failure = repr(exc)
            self.close()
            raise

    def _available(self):
        if (self._closing or self._failure or self._end is not None or len(self._cameras)!=3
                or any(g.closed for g in self.recorders.values())):
            raise RuntimeError("预览已结束或设备不完整")

    def prepare(self):
        """Create writers on the marking thread, while previews continue."""
        with self._mark_lock:
            self._available()
            if self._preparing or self._prepared:
                raise RuntimeError("不能重复准备录制")
            self._preparing = True
        writers = {}
        try:
            params = dict(codec=self.recording_config['codec'],queue_size=self.recording_config['queue_size'])
            origin = self.session_start_s if self.session_start_s is not None else 0.
            for name,gate in self.recorders.items():
                fps = self.config[name]['fps']
                if name=='hand_camera':
                    if gate.profile is None:
                        raise RuntimeError("腕部深度配置未就绪")
                    writer = writers[name] = WristRecorder(self.recording_dir,origin,fps=fps,**params)
                    writer.start(gate.profile)
                else:
                    writers[name] = AsyncVideoRecorder(camera_name=name,
                        output_path=self.recording_dir/(name+'.mp4'),fps=fps,
                        session_start_monotonic_s=origin,**params)
            with self._mark_lock:
                self._available()
                for name,writer in writers.items():
                    self.recorders[name].writer = writer
                self._prepared = True
        except BaseException as exc:
            self._failure = repr(exc)
            for writer in writers.values():
                try:
                    writer.close()
                except Exception as error:
                    self._failure += ' / '+repr(error)
            raise
        finally:
            with self._mark_lock:
                self._preparing = False

    def begin(self,start_s):
        start_s = _timestamp(start_s)
        with self._mark_lock:
            self._available()
            if not self._prepared or self._start is not None:
                raise RuntimeError("未准备录制或已开始")
            # The queues are still empty. Set every relative clock before
            # publishing a common start to the three independent producers.
            for name,gate in self.recorders.items():
                if name=='hand_camera':
                    gate.writer.start_s = start_s
                else:
                    gate.writer.session_start_monotonic_s = start_s
            self._start = start_s

    def end(self,end_s):
        with self._mark_lock:
            if self._end is None:
                self._end = _timestamp(end_s)

    def close(self):
        with self._mark_lock:
            if self._closing:
                return
            self._closing = True
        try:
            super().close()
            for gate in self.recorders.values():
                gate.close()
        except BaseException as exc:
            self._failure = repr(exc)
            raise
        self._closed = True

    def snapshot(self):
        data = super().snapshot()
        with self._mark_lock:
            data['marked_window'] = dict(prepared=self._prepared,start_s=self._start,end_s=self._end,
                closed=self._closed,error=self._failure,streams={
                    name:dict(skipped_preview=g.preview,skipped_after_end=g.late,
                              first_queued_s=g.first,last_queued_s=g.last,closed=g.closed)
                    for name,g in self.recorders.items()})
        return data
