"""Temporal exposure control: adapt to the scene without flickering.

Smoothing the *gamma parameter* with an EMA does not remove brightness
flicker that is already in the footage: a steady gamma passes the jitter
straight through. Flicker is therefore handled the way a video stabiliser
handles camera shake:

1. Estimate the global brightness step between consecutive frames.
2. Accumulate the steps into a brightness *path*.
3. Smooth the path with an EMA and correct each frame by the difference.

The step is the *median* per-pixel log ratio on a thumbnail, so an object
moving through the shot (a minority of pixels) does not pump the background.
Auto-gamma then follows an EMA of the flicker-free scene level.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import EnhancerConfig

_THUMB = (64, 36)
_MAX_LOG_GAIN = math.log(1.35)


class Ema:
    """Exponential moving average: ``y = alpha * x + (1 - alpha) * y_prev``."""

    def __init__(self, alpha: float) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.value: float | None = None

    def update(self, x: float) -> float:
        if self.value is None:
            self.value = float(x)
        else:
            self.value += self.alpha * (float(x) - self.value)
        return self.value

    def reset(self) -> None:
        self.value = None


@dataclass(frozen=True)
class Tone:
    """The exposure decision for one frame."""

    gamma: float = 1.0
    gain: float = 1.0
    scene_cut: bool = False


def auto_gamma(level: float, cfg: EnhancerConfig) -> float:
    """Gamma that moves ``level`` (0-1) to the nearest edge of the well-exposed band."""
    level = min(max(level, 1 / 255), 254 / 255)
    target = min(max(level, cfg.exposure_low), cfg.exposure_high)
    gamma = math.log(level) / math.log(target)
    return min(max(gamma, cfg.auto_gamma_min), cfg.auto_gamma_max)


class TemporalStabilizer:
    """Turns a stream of L channels into one :class:`Tone` per frame."""

    def __init__(self, cfg: EnhancerConfig) -> None:
        self.cfg = cfg
        self._path_ema = Ema(cfg.ema_alpha)
        self._level_ema = Ema(cfg.ema_alpha)
        self.reset()

    def reset(self) -> None:
        self._path_ema.reset()
        self._level_ema.reset()
        self._path = 0.0
        self._prev: np.ndarray | None = None

    def update(self, luma: np.ndarray) -> Tone:
        thumb = cv2.resize(luma, _THUMB, interpolation=cv2.INTER_AREA).astype(np.float32)
        step, cut = 0.0, False
        if self._prev is not None:
            valid = (self._prev > 8) & (thumb > 8) & (self._prev < 247) & (thumb < 247)
            if np.count_nonzero(valid) > 0.1 * valid.size:
                step = float(np.median(np.log(thumb[valid] / self._prev[valid])))
            # Judge cuts after removing the global step, so a flash is not a cut.
            residual = np.abs(thumb - np.clip(self._prev * math.exp(step), 0, 255)).mean()
            if residual > self.cfg.scene_cut_threshold:
                self.reset()
                step, cut = 0.0, True
        self._prev = thumb

        correction = 0.0
        if self.cfg.deflicker:
            self._path += step
            smooth = self._path_ema.update(self._path)
            correction = min(max(smooth - self._path, -_MAX_LOG_GAIN), _MAX_LOG_GAIN)
        gain = math.exp(correction)

        gamma = self.cfg.gamma
        if self.cfg.auto_gamma:
            level = float(np.median(thumb)) * gain / 255.0
            gamma *= auto_gamma(self._level_ema.update(level), self.cfg)
        return Tone(gamma=gamma, gain=gain, scene_cut=cut)
