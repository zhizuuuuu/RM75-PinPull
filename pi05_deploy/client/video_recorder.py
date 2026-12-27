"""Adapted from the user's LingBot recorder; encoding never blocks capture."""
from __future__ import annotations

import csv
import json
import queue
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from shared import clock


@dataclass(frozen=True)
class VideoRecorderStats:
    camera: str
    captured_frames: int
    recorded_frames: int
    dropped_frames: int
    error: str | None


class AsyncVideoRecorder:
    """Encode RGB frames without ever blocking the camera capture thread."""

    def __init__(
        self,
        *,
        camera_name: str,
        output_path: Path,
        fps: float,
        codec: str = "mp4v",
        queue_size: int = 30,
        flush_every_frames: int = 30,
        session_start_monotonic_s: float | None = None,
    ) -> None:
        if fps <= 0:
            raise ValueError("Video recording fps must be positive")
        if queue_size < 1:
            raise ValueError("Video recording queue_size must be at least 1")
        if len(codec) != 4:
            raise ValueError("Video recording codec must contain exactly four characters")

        self.camera_name = str(camera_name)
        self.output_path = Path(output_path)
        self.timestamps_path = self.output_path.with_name(
            f"{self.output_path.stem}_frames.csv"
        )
        self.metadata_path = self.output_path.with_name(
            f"{self.output_path.stem}_recording.json"
        )
        self.fps = float(fps)
        self.codec = str(codec)
        self.flush_every_frames = max(1, int(flush_every_frames))
        self.session_start_monotonic_s = float(
            clock.monotonic()
            if session_start_monotonic_s is None
            else session_start_monotonic_s
        )

        self._queue: "queue.Queue[tuple[int, float, np.ndarray] | None]" = queue.Queue(
            maxsize=int(queue_size)
        )
        self._lock = threading.Lock()
        self._closed = False
        self._captured_frames = 0
        self._recorded_frames = 0
        self._dropped_frames = 0
        self._error: BaseException | None = None
        self._error_reported = False
        self._thread = threading.Thread(
            target=self._encode_loop,
            name=f"video-recorder-{self.camera_name}",
            daemon=True,
        )
        self._thread.start()

    def submit(self, rgb: np.ndarray, captured_at_monotonic_s: float) -> bool:
        """Queue a frame for encoding, returning False when it must be dropped."""
        report_error: BaseException | None = None
        recorder_failed = False
        with self._lock:
            if self._closed:
                return False
            capture_index = self._captured_frames
            self._captured_frames += 1
            if self._error is not None:
                recorder_failed = True
                self._dropped_frames += 1
                if not self._error_reported:
                    self._error_reported = True
                    report_error = self._error

        if report_error is not None:
            print(f"[video:{self.camera_name}] recorder disabled after error: {report_error}")
        if recorder_failed:
            return False

        item = (
            capture_index,
            float(captured_at_monotonic_s),
            np.array(rgb, copy=True, order="C"),
        )
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            with self._lock:
                self._dropped_frames += 1
            return False

    def _encode_loop(self) -> None:
        writer = None
        timestamps_file = None
        try:
            import cv2

            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            timestamps_file = self.timestamps_path.open("w", newline="", encoding="utf-8")
            timestamps_writer = csv.DictWriter(
                timestamps_file,
                fieldnames=[
                    "capture_index",
                    "video_frame_index",
                    "monotonic_time_s",
                    "session_time_s",
                ],
            )
            timestamps_writer.writeheader()

            while True:
                try:
                    item = self._queue.get(timeout=0.2)
                except queue.Empty:
                    with self._lock:
                        if self._closed:
                            break
                    continue
                if item is None:
                    break
                capture_index, captured_at_s, rgb = item
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                    raise ValueError(
                        f"Expected uint8 HxWx3 RGB frame, got dtype={rgb.dtype}, shape={rgb.shape}"
                    )

                height, width = rgb.shape[:2]
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(self.output_path),
                        cv2.VideoWriter_fourcc(*self.codec),
                        self.fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(
                            f"VideoWriter failed to open {self.output_path} "
                            f"with codec={self.codec!r}"
                        )
                    print(
                        f"[video:{self.camera_name}] writing {self.output_path} "
                        f"({width}x{height}@{self.fps:g}, codec={self.codec})"
                    )

                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                writer.write(bgr)
                with self._lock:
                    video_frame_index = self._recorded_frames
                    self._recorded_frames += 1
                    recorded_frames = self._recorded_frames
                timestamps_writer.writerow(
                    {
                        "capture_index": capture_index,
                        "video_frame_index": video_frame_index,
                        "monotonic_time_s": f"{captured_at_s:.9f}",
                        "session_time_s": (
                            f"{captured_at_s - self.session_start_monotonic_s:.9f}"
                        ),
                    }
                )
                if recorded_frames % self.flush_every_frames == 0:
                    timestamps_file.flush()
        except BaseException as exc:
            with self._lock:
                self._error = exc
        finally:
            if writer is not None:
                writer.release()
            if timestamps_file is not None:
                timestamps_file.flush()
                timestamps_file.close()

    def stats(self) -> VideoRecorderStats:
        with self._lock:
            return VideoRecorderStats(
                camera=self.camera_name,
                captured_frames=self._captured_frames,
                recorded_frames=self._recorded_frames,
                dropped_frames=self._dropped_frames,
                error=None if self._error is None else repr(self._error),
            )

    def close(self, timeout_s: float = 10.0) -> VideoRecorderStats:
        with self._lock:
            already_closed = self._closed
            self._closed = True
        if already_closed:
            return self.stats()

        deadline_s = clock.monotonic() + max(0.0, float(timeout_s))
        while self._thread.is_alive():
            remaining_s = deadline_s - clock.monotonic()
            if remaining_s <= 0:
                break
            try:
                self._queue.put(None, timeout=min(0.2, remaining_s))
                break
            except queue.Full:
                continue
        self._thread.join(timeout=max(0.0, deadline_s - clock.monotonic()))

        if not self._thread.is_alive():
            with self._lock:
                unaccounted_frames = (
                    self._captured_frames
                    - self._recorded_frames
                    - self._dropped_frames
                )
                if unaccounted_frames > 0:
                    self._dropped_frames += unaccounted_frames

        stats = self.stats()
        metadata = {
            **asdict(stats),
            "video_path": str(self.output_path),
            "timestamps_path": str(self.timestamps_path),
            "fps": self.fps,
            "codec": self.codec,
            "session_start_monotonic_s": self.session_start_monotonic_s,
            "clock_info": clock.info(),
            "encoder_thread_stopped": not self._thread.is_alive(),
        }
        try:
            self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
            self.metadata_path.write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"[video:{self.camera_name}] failed to write recording metadata: {exc}")

        print(
            f"[video:{self.camera_name}] recorded={stats.recorded_frames}, "
            f"dropped={stats.dropped_frames}, captured={stats.captured_frames}"
        )
        if self._thread.is_alive():
            print(f"[video:{self.camera_name}] encoder did not stop within {timeout_s:.1f}s")
        if stats.error is not None and not self._error_reported:
            print(f"[video:{self.camera_name}] recorder error: {stats.error}")
        return stats
