"""Live mode: enhance a webcam or a playing video as it happens.

Three things keep it real-time on an ordinary laptop:

1. A reader thread keeps only the *newest* frame. When processing is slower than
   the camera, old frames are skipped instead of queuing up, so the delay stays short.
2. :class:`SpeedController` lowers the resolution when frames take too long and
   raises it again when there is time to spare.
3. The same :class:`VideoEnhancer` as everywhere else carries its exposure state from
   frame to frame, so the picture does not flicker.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from .analyze import Diagnosis, diagnose
from .config import PRESETS, EnhancerConfig
from .pipeline import VideoEnhancer
from .video_io import VideoError, compose_compare, fit_size

SIZES = (360, 480, 540, 720, 1080)
VIEWS = ("split", "enhanced", "original")
MAX_FPS = 30.0
_DIAGNOSE_FRAMES = 6


def live_config(preset: str) -> EnhancerConfig:
    """A preset with its noise filter swapped for a quicker one.

    The two-pass adaptive median is the best filter for specks but far too slow here. On
    compressed video a 3x3 median comes close to it (see the denoiser table in docs/DETAILS.md).
    Halving the area of the bilateral filter halves its cost.
    """
    config = PRESETS[preset]
    if config.denoise == "amf":
        return config.with_(denoise="median", median_ksize=3)
    return config.with_(bilateral_diameter=5)


class Capture(Protocol):
    """The part of ``cv2.VideoCapture`` that is used here."""

    def read(self) -> tuple[bool, Any]: ...
    def release(self) -> None: ...


@dataclass(frozen=True)
class LiveFrame:
    number: int
    captured: float
    image: np.ndarray


class LiveSource:
    """Reads frames in the background and hands out only the newest one."""

    def __init__(self, open_capture: Callable[[], Capture], fps: float, paced: bool) -> None:
        self.fps = min(max(fps, 1.0), MAX_FPS) if math.isfinite(fps) else MAX_FPS
        self.error = ""
        self._open = open_capture
        self._paced = paced  # a file must be slowed down to its own speed; a camera sets its own pace
        self._latest: LiveFrame | None = None
        self._ready = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)

    @classmethod
    def camera(cls, index: int = 0, width: int = 1280, height: int = 720) -> LiveSource:
        capture = cv2.VideoCapture(index)
        if not capture.isOpened():
            raise VideoError(f"Camera {index} could not be opened. Close other apps that use it and try again.")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cls(lambda: capture, capture.get(cv2.CAP_PROP_FPS) or MAX_FPS, paced=False)

    @classmethod
    def file(cls, path: str | Path) -> LiveSource:
        """Play a video at its own speed, again and again."""
        probe = cv2.VideoCapture(str(path))
        opened, fps = probe.isOpened(), probe.get(cv2.CAP_PROP_FPS)
        probe.release()
        if not opened:
            raise VideoError(f"{path} could not be opened as a video.")
        return cls(lambda: cv2.VideoCapture(str(path)), fps or 25.0, paced=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._ready:
            self._ready.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=3)

    def newer_than(self, number: int, timeout: float = 1.0) -> LiveFrame | None:
        """Wait for a frame after ``number``. Returns None on timeout or when stopped."""
        with self._ready:
            self._ready.wait_for(lambda: self._stop.is_set() or self.error
                                 or (self._latest is not None and self._latest.number > number), timeout)
            if self._stop.is_set() or self._latest is None or self._latest.number <= number:
                return None
            return self._latest

    def _read(self) -> None:
        capture, number, due = self._open(), 0, time.perf_counter()
        frames_this_pass = 0
        try:
            while not self._stop.is_set():
                ok, image = capture.read()
                if not ok:
                    if self._paced and frames_this_pass:  # end of the file: start again
                        capture.release()
                        capture, frames_this_pass = self._open(), 0
                        continue
                    self._fail("The camera or video stopped sending pictures.")
                    return
                frames_this_pass += 1
                number += 1
                with self._ready:
                    self._latest = LiveFrame(number, time.perf_counter(), image)
                    self._ready.notify_all()
                if self._paced:
                    due = max(due + 1 / self.fps, time.perf_counter() - 1 / self.fps)
                    self._stop.wait(max(0.0, due - time.perf_counter()))
        finally:
            capture.release()

    def _fail(self, message: str) -> None:
        with self._ready:
            self.error = message
            self._ready.notify_all()


class SpeedController:
    """Chooses the working resolution from how long recent frames took."""

    def __init__(self, fps: float, largest: int = 720, window: int = 15) -> None:
        self.budget = 1000.0 / fps
        self._sizes = [size for size in SIZES if size <= largest] or [SIZES[0]]
        self._index = len(self._sizes) - 1
        self._times: deque[float] = deque(maxlen=window)
        self._calm = 0
        self._patience = 90
        self._grew = False

    @property
    def size(self) -> int:
        return self._sizes[self._index]

    def update(self, milliseconds: float) -> int:
        """Record one frame's processing time and return the size for the next frame."""
        self._times.append(milliseconds)
        if len(self._times) < 5:
            return self.size
        typical = float(np.median(self._times))
        if typical > 0.95 * self.budget and self._index > 0:
            # Measured on this pipeline, time follows the side length rather than the area,
            # because small frames gain less from extra threads. Go straight to a size that fits.
            fits = [i for i in range(self._index) if typical * self._sizes[i] / self.size <= 0.9 * self.budget]
            if self._grew:
                self._patience *= 2  # the last step up was a mistake, so wait longer before the next
            self._move((fits[-1] if fits else 0) - self._index)
        elif self._index + 1 < len(self._sizes) and len(self._times) == self._times.maxlen:
            growth = self._sizes[self._index + 1] / self.size
            # Ask for a long calm period before growing, so the size does not jump up and down.
            self._calm = self._calm + 1 if typical * growth < 0.8 * self.budget else 0
            if self._calm >= self._patience:
                self._move(1)
        return self.size

    def _move(self, step: int) -> None:
        self._index += step
        self._grew = step > 0
        self._times.clear()
        self._calm = 0


class LiveSession:
    """Runs the enhancer on a source and keeps the newest result as a JPEG."""

    def __init__(self, source: LiveSource, preset: str = "auto", view: str = "split", largest: int = 720) -> None:
        self.source = source
        self._speed = SpeedController(source.fps, largest)
        self._lock = threading.Condition()
        self._jpeg = b""
        self._sequence = 0
        self._running = False
        self._finished: deque[float] = deque(maxlen=60)
        self._delays: deque[float] = deque(maxlen=60)
        self._work: deque[float] = deque(maxlen=60)
        self._skipped = 0
        self._shape = (0, 0)
        self._summary = ""
        self._view = "split"
        self._preset = "auto"
        self._pending = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.choose(preset=preset, view=view)

    def choose(self, *, preset: str | None = None, view: str | None = None) -> None:
        """Change the settings while running."""
        if preset is not None and preset != "auto" and preset not in PRESETS:
            raise ValueError(f"unknown preset: {preset}")
        if view is not None and view not in VIEWS:
            raise ValueError(f"unknown view: {view}")
        with self._lock:
            if preset is not None:
                self._preset, self._pending = preset, True
            if view is not None:
                self._view = view

    def start(self) -> None:
        self._running = True
        self.source.start()
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self.source.stop()
        with self._lock:
            self._lock.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=3)

    @property
    def running(self) -> bool:
        return self._running

    def next_jpeg(self, after: int, timeout: float = 2.0) -> tuple[int, bytes] | None:
        with self._lock:
            self._lock.wait_for(lambda: self._sequence > after or not self._running, timeout)
            return (self._sequence, self._jpeg) if self._sequence > after else None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            times = list(self._finished)
            span = times[-1] - times[0] if len(times) > 1 else 0.0
            return {
                "running": self._running and not self.source.error,
                "error": self.source.error,
                "fps": round((len(times) - 1) / span, 1) if span else 0.0,
                "source_fps": round(self.source.fps, 1),
                "delay_ms": round(float(np.median(self._delays)), 1) if self._delays else 0.0,
                "work_ms": round(float(np.median(self._work)), 1) if self._work else 0.0,
                "width": self._shape[1],
                "height": self._shape[0],
                "frames": self._sequence,
                "skipped": self._skipped,
                "preset": self._preset,
                "view": self._view,
                "summary": self._summary,
            }

    def _run(self) -> None:
        """Enhance the newest frame, then hand it over for encoding while the next one starts."""
        enhancer = VideoEnhancer(live_config("balanced"), live=True)
        seen = 0
        samples: list[np.ndarray] = []
        with ThreadPoolExecutor(max_workers=2) as background:
            encoding: Future[float] | None = None
            checking: Future[Diagnosis] | None = None
            while self._running:
                frame = self.source.newer_than(seen)
                if frame is None:
                    if self.source.error:
                        break
                    continue
                begun = time.perf_counter()
                skipped, seen = frame.number - seen - 1, frame.number

                with self._lock:
                    preset, view, pending = self._preset, self._view, self._pending
                    self._pending = False
                if pending:
                    samples, checking = [], None
                    self._set_summary("Checking the picture…" if preset == "auto" else "")
                    if preset != "auto":
                        enhancer = VideoEnhancer(live_config(preset), live=True)
                if preset == "auto" and len(samples) < _DIAGNOSE_FRAMES:
                    samples.append(frame.image)
                    if len(samples) == _DIAGNOSE_FRAMES:
                        checking = background.submit(diagnose, samples)
                if checking is not None and checking.done():
                    found, checking = checking.result(), None
                    enhancer = VideoEnhancer(live_config(found.preset), live=True)
                    self._set_summary(found.summary)

                image, source = self._shrink(frame.image, enhancer.config.denoise == "median")
                result = enhancer.process_frame(source).image
                work = (time.perf_counter() - begun) * 1000
                if encoding is not None:
                    work = max(work, encoding.result())
                encoding = background.submit(self._publish, frame, image, result, view, skipped, work)
                if checking is None and seen > 10:  # the check and the first frames are not typical
                    self._speed.update(work)
        self._running = False
        with self._lock:
            self._lock.notify_all()

    def _shrink(self, image: np.ndarray, specks: bool) -> tuple[np.ndarray, np.ndarray]:
        """Return the picture at working size, as it was and as the enhancer should receive it."""
        height, width = image.shape[:2]
        size = fit_size(width, height, self._speed.size)
        if size == (width, height):
            return image, image
        # Area averaging is slow unless the size is exactly halved; for small steps linear looks the same.
        method = cv2.INTER_LINEAR if width < 2 * size[0] else cv2.INTER_AREA
        small = cv2.resize(image, size, interpolation=method)
        if not specks:
            return small, small
        # Shrinking smears specks into their neighbours, so take most of them out first.
        return small, cv2.resize(cv2.medianBlur(image, 3), size, interpolation=method)

    def _publish(self, frame: LiveFrame, image: np.ndarray, result: np.ndarray, view: str,
                 skipped: int, work: float) -> float:
        """Encode one picture for the page. Returns the time it took in milliseconds."""
        begun = time.perf_counter()
        shown = result if view == "enhanced" else image
        if view == "split":
            shown = compose_compare(image, result, "split")
        _, buffer = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, 85])
        done = time.perf_counter()
        with self._lock:
            self._jpeg = buffer.tobytes()
            self._sequence += 1
            self._skipped += skipped
            self._shape = shown.shape[:2]
            self._finished.append(done)
            self._delays.append((done - frame.captured) * 1000)
            self._work.append(work)
            self._lock.notify_all()
        return (done - begun) * 1000

    def _set_summary(self, text: str) -> None:
        with self._lock:
            self._summary = text
