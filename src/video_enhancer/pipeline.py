"""The one enhancement pipeline used by the app, the CLI and the benchmarks.

    BGR -> denoise -> LAB -> exposure -> CLAHE -> FFT sharpen -> mix -> BGR
                       |                                          |
                       +------------- A, B untouched -------------+
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import EnhancerConfig
from .filters import apply_clahe, denoise, sharpen_fft, sharpen_live, tone_lut
from .temporal import TemporalStabilizer, Tone

STAGES = ("denoise", "color_in", "exposure", "contrast", "sharpen", "mix_color_out")


@dataclass
class FrameResult:
    """Output of :meth:`VideoEnhancer.process_frame`."""

    image: np.ndarray
    tone: Tone
    #: Milliseconds spent in each entry of ``STAGES``.
    timings: dict[str, float]
    #: BGR image after each step; filled only when ``trace=True``.
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    #: Enhanced LAB before the (lossy, gamut-clipped) conversion back to BGR.
    lab: np.ndarray | None = None
    #: LAB of the denoised frame, i.e. the chroma that must be preserved.
    lab_reference: np.ndarray | None = None


class VideoEnhancer:
    """Stateful enhancer: feed frames in order, call :meth:`reset` between clips."""

    def __init__(self, config: EnhancerConfig | None = None, *, live: bool = False) -> None:
        self.config = config or EnhancerConfig()
        self._sharpen = sharpen_live if live else sharpen_fft
        self.stabilizer = TemporalStabilizer(self.config)

    def reset(self) -> None:
        self.stabilizer.reset()

    def process_frame(self, frame: np.ndarray, *, tone: Tone | None = None,
                      trace: bool = False) -> FrameResult:
        """Enhance one BGR ``uint8`` frame.

        Passing ``tone`` replays a recorded exposure decision and leaves the
        temporal state alone, so a single frame can be inspected out of order
        and still look exactly as it does in the rendered video.
        """
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("expected a uint8 BGR frame of shape (H, W, 3)")
        cfg = self.config
        timings: dict[str, float] = {}
        stages: dict[str, np.ndarray] = {}
        clock = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            timings[name] = timings.get(name, 0.0) + (now - clock) * 1000.0
            clock = now

        clean = denoise(frame, cfg) if cfg.denoise_scope == "color" else frame
        lap("denoise")

        lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB)
        luma = cv2.extractChannel(lab, 0)
        lap("color_in")

        if cfg.denoise_scope == "luma":
            luma = denoise(luma, cfg)
            cv2.insertChannel(luma, lab, 0)
            lap("denoise")

        if tone is None:
            tone = self.stabilizer.update(luma)
        exposed = cv2.LUT(luma, tone_lut(tone.gamma, tone.gain))
        lap("exposure")

        contrasted = (apply_clahe(exposed, cfg.clahe_clip, cfg.clahe_tiles, cfg.clahe_min_tile_px)
                      if cfg.clahe else exposed)
        lap("contrast")

        sharpened = self._sharpen(contrasted, cfg.sharpen_amount, cfg.sharpen_cutoff)
        lap("sharpen")

        # Mix with the *denoised* luma. The original blended in 30% of the raw
        # frame, which put a third of the noise back after removing it. The
        # flicker correction stays at full strength for the same reason.
        if cfg.strength < 1:
            base = luma if tone.gain == 1 else cv2.LUT(luma, tone_lut(1.0, tone.gain))
            mixed = cv2.addWeighted(sharpened, cfg.strength, base, 1 - cfg.strength, 0)
        else:
            mixed = sharpened
        out_lab = lab.copy()
        cv2.insertChannel(mixed, out_lab, 0)
        image = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)
        lap("mix_color_out")

        if trace:
            def recolor(channel: np.ndarray) -> np.ndarray:
                tmp = lab.copy()
                cv2.insertChannel(channel, tmp, 0)
                return cv2.cvtColor(tmp, cv2.COLOR_LAB2BGR)

            stages = {"Original": frame, "Denoised": recolor(luma), "Exposure": recolor(exposed),
                      "Local contrast": recolor(contrasted), "Sharpened": recolor(sharpened),
                      "Final mix": image}
        return FrameResult(image, tone, timings, stages, out_lab if trace else None,
                           lab if trace else None)


def enhance_image(image: np.ndarray, config: EnhancerConfig | None = None) -> np.ndarray:
    """Enhance a single still image with a fresh temporal state."""
    return VideoEnhancer(config).process_frame(image).image
