"""One bounded wrist RGB-D queue. No SDK, cameras, networking or UI.

depth.bin is a sequence of self-contained little-endian WZ16 blocks. Each
has a fixed header, UTF-8 JSON index fields (also in depth_frames.csv), then
one independent zlib stream of contiguous native and registered uint16 images.
The CRC covers both the index fields and compressed bytes. A truncated tail
does not prevent reading intact earlier blocks.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import asdict, dataclass
import json
import math
from numbers import Integral
from pathlib import Path
import queue
import struct
import threading
import time
import zlib

import numpy as np


STAMP = ("color","depth","color_ms","depth_ms","color_domain","depth_domain","host_received_s")
SHAPES = ("native_h","native_w","aligned_h","aligned_w")
INDEX = ("video_frame_index", *STAMP, "aligned_valid_fraction", "capture_index", "offset", *SHAPES)
DEPTH_FIELDS = (*INDEX, "length", "crc32")
VIDEO_FIELDS = ("capture_index","video_frame_index","monotonic_time_s","session_time_s")
DROP_FIELDS = ("reason", "first_capture_index", "last_capture_index",
               "first_received_s", "last_received_s", "count")
HEADER = struct.Struct("<4sIII")   # magic, metadata bytes, compressed bytes, CRC32
MAGIC = b"WZ16"
MAX_BYTES = 96 << 20


@dataclass(frozen=True)
class VideoRecorderStats:
    camera: str
    captured_frames: int
    recorded_frames: int
    dropped_frames: int
    error: str | None


def _uint(v):
    if isinstance(v,str) and v.isascii() and v.isdecimal():
        v = int(v)
    if isinstance(v,bool) or not isinstance(v,Integral) or v < 0:
        raise ValueError("invalid nonnegative index")
    return int(v)


def _real(v):
    if isinstance(v,(bool,np.bool_)) or v is None or not math.isfinite(float(v)):
        raise ValueError("nonfinite time or fraction")
    return float(v)


def _stamp(s):
    try:
        result = {k:s[k] for k in STAMP}
    except (KeyError,TypeError) as exc:
        raise ValueError("missing RGB-D timestamp fields") from exc
    for k in ("color","depth"):
        result[k] = _uint(result[k])
        domain = result[k+"_domain"]
        if not isinstance(domain,str) or not domain.strip() or len(domain)>128:
            raise ValueError("missing clock domain")
        result[k+"_ms"] = _real(result[k+"_ms"])
    result["host_received_s"] = _real(result["host_received_s"])
    return result


def _profile_shapes(profile):
    if not isinstance(profile,dict):
        raise ValueError("expected wrist profile")
    if not ({"color","depth"} & profile.keys()):
        return None
    try:
        wh = [profile[k]["wh"] for k in ("depth","color")]
        if any(len(pair)!=2 for pair in wh):
            raise ValueError("expected width and height")
        return tuple(_uint(x) for pair in wh for x in reversed(pair))
    except (KeyError,TypeError) as exc:
        raise ValueError("invalid camera dimensions") from exc


def _raw_size(shape):
    nh,nw,ah,aw = shape
    n = 2*(nh*nw+ah*aw)
    if min(shape) <= 0 or n>MAX_BYTES:
        raise ValueError("invalid depth block dimensions")
    return n


def _metadata(row):
    return json.dumps({k:str(row[k]) for k in INDEX},ensure_ascii=False,
                      separators=(",",":")).encode("utf-8")


def _parse(row):
    try:
        offset,length,crc = (_uint(row[k]) for k in ("offset","length","crc32"))
        shape = tuple(_uint(row[k]) for k in SHAPES)
        raw_size = _raw_size(shape)
        _stamp(row)
        if (_uint(row["capture_index"]) < _uint(row["video_frame_index"])
                or not 0 <= _real(row["aligned_valid_fraction"]) <= 1 or crc > 0xffffffff
                or not HEADER.size + len(_metadata(row)) < length <= raw_size*2+4096):
            raise ValueError("invalid depth index")
        return offset,length,crc,shape
    except (KeyError,TypeError,OverflowError) as exc:
        raise ValueError("invalid depth index") from exc


def validate_index(video_dir, rows):
    """Fast whole-file structural check. CRC and pixels are checked on read."""
    directory = Path(video_dir)
    shape = _profile_shapes(json.loads((directory/"depth_profile.json").read_text(encoding="utf-8-sig")))
    end, capture = 0, -1
    for i,row in enumerate(rows):
        offset,length,_,dims = _parse(row)
        if (_uint(row["video_frame_index"]) != i or _uint(row["capture_index"]) <= capture
                or offset != end or (shape is not None and dims != shape)):
            raise ValueError(f"discontinuous RGB-D index at {i}")
        shape, capture, end = dims, _uint(row["capture_index"]), end+length
    if not end or (directory/"depth.bin").stat().st_size != end:
        raise ValueError("empty or inconsistent depth file size")


def read_depth(video_dir,row):
    """Read exactly one DictReader row. Return independent uint16 arrays."""
    offset,length,crc,shape = _parse(row)
    meta = _metadata(row)
    with (Path(video_dir)/"depth.bin").open("rb") as f:
        if offset > (1<<63)-1:
            raise ValueError("invalid file offset")
        f.seek(offset)
        head = f.read(HEADER.size)
        if len(head)!=HEADER.size:
            raise ValueError("truncated depth block")
        magic,n,z,actual = HEADER.unpack(head)
        if (magic!=MAGIC or n!=len(meta) or n+z+HEADER.size!=length
                or actual!=crc or f.read(n)!=meta):
            raise ValueError("depth block and index disagree")
        compressed = f.read(z)
    if len(compressed)!=z or zlib.crc32(compressed,zlib.crc32(meta))!=crc:
        raise ValueError("truncated or corrupt depth payload")
    size = _raw_size(shape)
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(compressed,size+1)
    except zlib.error as exc:
        raise ValueError("invalid depth compression") from exc
    if len(raw)!=size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("incorrect depth length")
    a,b,h,w = shape
    values = np.frombuffer(raw,dtype="<u2")
    native = values[:a*b].reshape(a,b).astype(np.uint16,copy=True)
    aligned = values[a*b:].reshape(h,w).astype(np.uint16,copy=True)
    if np.count_nonzero(aligned)/aligned.size != float(row["aligned_valid_fraction"]):
        raise ValueError("wrong aligned coverage")
    return native,aligned


def _compress(native,aligned):
    """Only this frame's owned arrays. No file or shared recorder state."""
    then = time.perf_counter()
    coverage = np.count_nonzero(aligned)/aligned.size
    zipper = zlib.compressobj(1)
    packed = zipper.compress(native)+zipper.compress(aligned)+zipper.flush()
    return packed,coverage,time.perf_counter()-then


def _block(row,packed):
    # The previous compressed length and therefore this offset are known
    # only in the ordered writer. Keep the original WZ16 metadata and CRC.
    meta = _metadata(row)
    crc = zlib.crc32(packed,zlib.crc32(meta))
    head = HEADER.pack(MAGIC,len(meta),len(packed),crc)
    row.update(length=len(head)+len(meta)+len(packed),crc32=crc)
    return head+meta+packed


class WristRecorder:
    """Two independent depth encoders, one ordered RGB/depth writer.

    Admission is before pool submission. Every future occupies one bounded
    queue slot or belongs to the one frame being written. The producer never
    waits on compression or I/O. Queue overflow discards the entire frameset.
    """

    def __init__(self,video_dir,session_start_s,fps=30,codec="mp4v",queue_size=30):
        self.dir = Path(video_dir)
        self.fps, self.codec, self.start_s = _real(fps), codec, _real(session_start_s)
        if self.fps<=0 or not isinstance(codec,str) or len(codec)!=4 or _uint(queue_size)<1:
            raise ValueError("invalid video settings")
        self._queue = queue.Queue(maxsize=int(queue_size))
        self._lock = threading.Lock()
        self._closing = threading.Lock()
        self._thread = self._result = self._error = self._shape = None
        self._pool = None
        self._workers = 2
        self._pending_drop = None
        self._full_count = self._peak_queue = 0
        self._timing = {}
        self._closed = self._owned = False
        self._captured = self._recorded = self._dropped = 0
        self.output_path = self.dir/"hand_camera.mp4"
        self.timestamps_path = self.dir/"hand_camera_frames.csv"
        self.metadata_path = self.dir/"hand_camera_recording.json"
        self.drops_path = self.dir/"hand_camera_drops.csv"

    def start(self,profile):
        with self._lock:
            if self._closed or self._thread is not None or self._error is not None:
                raise RuntimeError("recorder already started or closed")
            self._shape = _profile_shapes(profile)
            if self._shape is not None:
                _raw_size(self._shape)
            text = json.dumps(profile,indent=2,ensure_ascii=False,allow_nan=False)
            try:
                self.dir.mkdir(parents=True,exist_ok=True)
                for p in (self.output_path,self.timestamps_path,self.metadata_path,self.drops_path,
                          self.dir/"depth_frames.csv",self.dir/"depth.bin"):
                    if p.exists():
                        raise FileExistsError(p)
                with (self.dir/"depth_profile.json").open("x",encoding="utf-8") as f:
                    self._owned = True
                    f.write(text)
                self._pool = ThreadPoolExecutor(max_workers=self._workers,thread_name_prefix="wrist-z16")
                thread = threading.Thread(target=self._worker,name="wrist-rgbd-encoder",daemon=True)
                thread.start()
                self._thread = thread
            except BaseException as exc:
                self._error = exc
                if self._pool is not None:
                    self._pool.shutdown(wait=False,cancel_futures=True)
                raise

    def submit(self,rgb,native,aligned,stamp):
        """Do not wait for encoding. Full queues drop the whole frame set."""
        with self._lock:
            if self._error is not None:
                raise RuntimeError("wrist encoder failed") from self._error
            if self._closed:
                return False
            if self._thread is None:
                raise RuntimeError("wrist recorder has not started")
            info = _stamp(stamp)
            if (not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3
                    or any(not isinstance(a,np.ndarray) or a.dtype!=np.uint16 or a.ndim!=2
                           for a in (native,aligned)) or aligned.shape!=rgb.shape[:2]):
                raise ValueError("expected RGB uint8 and native/registered uint16 depth")
            shape = native.shape+aligned.shape
            _raw_size(shape)
            if self._shape is not None and self._shape!=shape:
                raise ValueError("wrist dimensions changed or disagree with profile")
            self._shape = shape
            index = self._captured
            self._captured += 1
            if self._queue.full():
                self._dropped += 1
                self._full_count += 1
                at = info["host_received_s"]
                if self._pending_drop is None:
                    self._pending_drop = dict(reason="queue_full",first_capture_index=index,
                                              first_received_s=at,count=0)
                self._pending_drop.update(last_capture_index=index,last_received_s=at)
                self._pending_drop["count"] += 1
                return False
            try:
                color = rgb.copy(order="C")
                job = self._pool.submit(_compress,native.astype("<u2",order="C",copy=True),
                                        aligned.astype("<u2",order="C",copy=True))
                self._queue.put_nowait((index,info,color,shape,job,self._pending_drop))
            except BaseException as exc:
                self._error = exc
                raise
            self._pending_drop = None
            self._peak_queue = max(self._peak_queue,self._queue.qsize())
            return True

    def _worker(self):
        try:
            self._encode()
        except BaseException as exc:
            with self._lock:
                if self._error is None:
                    self._error = exc
        finally:
            # close() joins this thread, which owns compression shutdown too.
            # On failure do not retain any remaining frames through the queue.
            self._pool.shutdown(wait=True,cancel_futures=True)
            while not self._queue.empty():
                self._queue.get_nowait()

    def _duration(self,name,elapsed):
        # Under _lock, one fixed-size accumulator per stage, no frame history.
        totals = self._timing.setdefault(name,dict(total_s=0.,max_s=0.))
        totals["total_s"] += elapsed
        totals["max_s"] = max(totals["max_s"],elapsed)

    def _encode(self):
        import cv2
        writer = None
        with ExitStack() as stack:
            depths = stack.enter_context((self.dir/"depth.bin").open("xb",buffering=512*1024))
            times = stack.enter_context(self.timestamps_path.open("x",encoding="utf-8",newline=""))
            index = stack.enter_context((self.dir/"depth_frames.csv").open("x",encoding="utf-8",newline=""))
            drops = stack.enter_context(self.drops_path.open("x",encoding="utf-8",newline=""))
            missing = csv.DictWriter(drops,fieldnames=DROP_FIELDS)
            missing.writeheader()
            video = csv.DictWriter(times,fieldnames=VIDEO_FIELDS)
            table = csv.DictWriter(index,fieldnames=DEPTH_FIELDS)
            video.writeheader()
            table.writeheader()
            offset = i = 0
            while True:
                try:
                    capture,stamp,rgb,shape,job,gap = self._queue.get(timeout=.05)
                except queue.Empty:
                    with self._lock:
                        if self._closed and self._queue.empty():
                            break
                    continue
                if gap:
                    missing.writerow(gap)
                nh,nw,h,w = shape
                if writer is None:
                    writer = cv2.VideoWriter(str(self.output_path),cv2.VideoWriter_fourcc(*self.codec),
                                             self.fps,(w,h))
                    stack.callback(writer.release)
                    if not writer.isOpened():
                        raise RuntimeError("cannot open hand_camera.mp4")
                at = stamp["host_received_s"]
                waiting = time.perf_counter()
                packed,coverage,compression_s = job.result()
                ready = time.perf_counter()
                # A bounded close may already have reported a timeout while
                # compression was stalled. Never start another video write
                # after observing that failure. In-flight I/O cannot be killed.
                with self._lock:
                    if self._error is not None:
                        return
                row = dict(stamp,video_frame_index=i,capture_index=capture,offset=offset,
                           native_h=nh,native_w=nw,aligned_h=h,aligned_w=w,
                           aligned_valid_fraction=coverage)
                block = _block(row,packed)
                encode = time.perf_counter()
                if writer.write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)) is False:
                    raise OSError("video frame write failed")
                writing = time.perf_counter()
                if depths.write(block)!=len(block):
                    raise OSError("short RGB-D block write")
                video.writerow(dict(capture_index=capture,video_frame_index=i,
                                    monotonic_time_s=at,session_time_s=at-self.start_s))
                table.writerow(row)
                offset += len(block)
                i += 1
                if i%30==0:
                    for f in (depths,times,index,drops):
                        f.flush()
                done = time.perf_counter()
                with self._lock:
                    if self._error is not None:
                        return
                    self._duration("depth_compression",compression_s)
                    self._duration("writer_wait_for_depth",ready-waiting)
                    self._duration("metadata_crc",encode-ready)
                    self._duration("mp4_and_color",writing-encode)
                    self._duration("depth_and_csv_including_flush",done-writing)
                    self._recorded = i
            if self._pending_drop:
                missing.writerow(self._pending_drop)
        if i and self.output_path.stat().st_size==0:
            raise OSError("empty wrist video")
        if (self.dir/"depth.bin").stat().st_size!=offset:
            raise OSError("unexpected depth file size")

    def stats(self):
        with self._lock:
            return self._result or VideoRecorderStats("hand_camera",self._captured,self._recorded,
                                                      self._dropped,repr(self._error) if self._error else None)

    def close(self,timeout_s=10.):
        """Drain once and persist any worker failure, even with no new submit."""
        with self._closing:
            with self._lock:
                if self._result is not None:
                    return self._result
                self._closed = True
                thread = self._thread
            if thread is not None:
                thread.join(max(0.,_real(timeout_s)))
            stopped = thread is None or not thread.is_alive()
            with self._lock:
                if not stopped:
                    self._error = self._error or TimeoutError("wrist encoder did not stop")
                self._dropped = self._captured-self._recorded
                if self._dropped!=self._full_count and self._error is None:
                    self._error = RuntimeError("wrist queue did not drain completely")
            stats = self.stats()
            if self._owned:
                info = time.get_clock_info("perf_counter")
                clock = dict(function="time.perf_counter",implementation=info.implementation,
                             monotonic=info.monotonic,adjustable=info.adjustable,resolution_s=info.resolution,
                             timestamp_scope="Local host; undefined reference point; not UTC or controller time")
                meta = dict(asdict(stats),video_path=str(self.output_path),timestamps_path=str(self.timestamps_path),
                            fps=self.fps,codec=self.codec,session_start_monotonic_s=self.start_s,
                            clock_info=clock,encoder_thread_stopped=stopped,depth_format="WZ16-zlib-v1",
                            pipeline=dict(depth_workers=self._workers,queue_size=self._queue.maxsize,
                                observed_queue_high=self._peak_queue,queue_full_frames=self._full_count,
                                other_unconfirmed_frames=self._dropped-self._full_count,
                                drop_ranges=self.drops_path.name,stage_times=self._timing))
                try:
                    with self.metadata_path.open("x",encoding="utf-8") as f:
                        json.dump(meta,f,indent=2,ensure_ascii=False,allow_nan=False)
                except Exception as exc:
                    with self._lock:
                        self._error = self._error or exc
                    stats = self.stats()
            with self._lock:
                self._result = stats
            return stats
