"""Find out what is wrong with a picture, so users need not know filter names."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

#: Decision limits. On 17 test pictures, clean ones reach a speck share of at most
#: 0.0055 (grass), while 1% noise, or 5% noise after H.264, gives at least 0.0115.
SPECK_SHARE = 0.009
DARK_LEVEL = 0.36
GRAIN_SIGMA = 4.4
#: Percent. Steady clips stay below 0.2; a 7% exposure error gives about 15.
FLICKER_LIMIT = 1.5


@dataclass(frozen=True)
class Diagnosis:
    """Measured problems and the preset that addresses the most damaging one."""

    preset: str
    #: Median brightness, 0 (black) to 1 (white).
    level: float
    #: Estimated noise standard deviation in levels.
    grain: float
    #: Share of isolated extreme pixels in smooth areas.
    specks: float
    #: Frame-to-frame brightness jitter in percent; 0 for photos.
    flicker: float = 0.0

    @property
    def summary(self) -> str:
        text = self._picture_summary
        if self.flicker > FLICKER_LIMIT:
            if self.preset == "balanced":
                return "The brightness flickers, so it is being steadied."
            return f"{text} Its brightness flickers, so that is being steadied too."
        return text

    @property
    def _picture_summary(self) -> str:
        if self.preset == "impulse_noise":
            return "Found scattered specks, so they are being removed first."
        if self.preset == "low_light":
            extra = " It is grainy too, so that is being smoothed." if self.grain > GRAIN_SIGMA else ""
            return f"This looks dark, so the shadows are being lifted.{extra}"
        if self.preset == "grainy":
            return "Found visible grain, so it is being smoothed."
        return "No major problems found, so this is a light touch of contrast and sharpness."


def _smooth_areas(luma: np.ndarray) -> np.ndarray:
    """Mask of the calmest half of the picture, where deviations must be noise."""
    base = cv2.medianBlur(luma, 5)
    gx = cv2.Sobel(base, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(base, cv2.CV_32F, 0, 1)
    activity = cv2.blur(cv2.magnitude(gx, gy), (9, 9))
    # Clipped black and white areas hide noise, so they would bias the estimate.
    usable = (base > 8) & (base < 247)
    if usable.mean() < 0.05:
        usable = np.ones_like(usable)
    return usable & (activity <= np.percentile(activity[usable], 50))


def _measure(image: np.ndarray) -> tuple[float, float, float]:
    h, w = image.shape[:2]
    luma = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 0]
    level = float(np.median(luma)) / 255.0
    # Judge noise on a crop at native resolution: downscaling would average it away.
    ch, cw = min(h, 1080), min(w, 1920)
    y, x = (h - ch) // 2, (w - cw) // 2
    crop = image[y:y + ch, x:x + cw]
    if min(crop.shape[:2]) < 16:
        return level, 0.0, 0.0
    calm = _smooth_areas(np.ascontiguousarray(luma[y:y + ch, x:x + cw]))
    residual = cv2.absdiff(crop, cv2.medianBlur(crop, 5)).max(axis=2).astype(np.float32)
    # Gaussian sigma from the median of the largest of three absolute residuals.
    grain = float(np.median(residual[calm])) / 1.26
    # Grass and fur also have strong outliers, but theirs come in clusters. A speck
    # stands alone, so compare it with the ring around its (possibly smeared) 3x3 core.
    ring = (25 * cv2.blur(residual, (5, 5)) - 9 * cv2.blur(residual, (3, 3))) / 16
    alone = (residual > max(45.0, 6.0 * grain)) & (residual > 5.0 * ring)
    specks = float(alone[calm].mean())
    return level, grain, specks


def diagnose(images: np.ndarray | Sequence[np.ndarray], flicker: float = 0.0) -> Diagnosis:
    """Measure one BGR image, or several frames of a clip, and choose a preset.

    Every preset except ``denoise_only`` removes flicker, so ``flicker`` only
    affects the explanation.
    """
    frames = [images] if isinstance(images, np.ndarray) else list(images)
    if not frames:
        raise ValueError("diagnose needs at least one image")
    level, grain, specks = (float(v) for v in np.median([_measure(f) for f in frames], axis=0))
    if specks > SPECK_SHARE:
        preset = "impulse_noise"
    elif level < DARK_LEVEL:
        preset = "low_light"
    elif grain > GRAIN_SIGMA:
        preset = "grainy"
    else:
        preset = "balanced"
    return Diagnosis(preset, level, grain, specks, flicker)
