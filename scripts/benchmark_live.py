#!/usr/bin/env python3
"""Measure live mode on this computer: frames per second, delay and working size.

    python scripts/benchmark_live.py

Frames come from memory at 30 per second, as from a 720p webcam, so the result does not
depend on how fast a video file can be decoded. Takes about a minute.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from video_enhancer.live import LiveSession, LiveSource
from video_enhancer.synthetic import DEMOS, demo_frames

FPS, WARM_UP, MEASURE = 30.0, 6.0, 8.0


class MemoryCamera:
    """Hands out ready-made frames at a steady rate."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames, self._number, self._start = frames, count(), time.perf_counter()

    def read(self) -> tuple[bool, np.ndarray]:
        number = next(self._number)
        time.sleep(max(0.0, self._start + number / FPS - time.perf_counter()))
        return True, self._frames[number % len(self._frames)].copy()

    def release(self) -> None:
        pass


def draw(name: str) -> list[np.ndarray]:
    return [bad for _, bad in demo_frames(DEMOS[name], width=1280, height=720, fps=FPS, seconds=0.5)]


def main() -> None:
    with ThreadPoolExecutor() as pool:
        clips = dict(zip(DEMOS, pool.map(draw, DEMOS), strict=True))
    print("| Footage (720p, 30 fps) | Shown | Delay | Working size |\n| --- | ---: | ---: | ---: |")
    for name, frames in clips.items():
        session = LiveSession(LiveSource(lambda frames=frames: MemoryCamera(frames), FPS, paced=False))
        session.start()
        time.sleep(WARM_UP)
        before = session.stats()["frames"]
        time.sleep(MEASURE)
        stats = session.stats()
        session.stop()
        shown = (stats["frames"] - before) / MEASURE
        print(f"| {name} | {shown:.0f} fps | {stats['delay_ms']:.0f} ms | {stats['height']}p |", flush=True)


if __name__ == "__main__":
    main()
