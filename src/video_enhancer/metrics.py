"""Image-quality and stability metrics.

Read PSNR and SSIM according to the reference they are given:

* against a **clean reference** they measure *recovery* (higher is better);
* against the **raw input** they only measure *how much changed*. A pipeline
  that does nothing scores a perfect 1.0, so this is never a quality score.
"""
from __future__ import annotations

import cv2
import numpy as np


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB for uint8 images; ``inf`` when they are identical."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float("inf") if np.array_equal(a, b) else float(cv2.PSNR(a, b))


def _gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def ssim(a: np.ndarray, b: np.ndarray, max_side: int | None = None) -> float:
    """Mean SSIM on luma with a 7x7 uniform window.

    Matches ``skimage.metrics.structural_similarity`` defaults (the tests check
    this) while using OpenCV box filters. ``max_side`` optionally downsizes both
    images first, trading accuracy for speed.
    """
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    x, y = _gray(a), _gray(b)
    if max_side and max(x.shape) > max_side:
        scale = max_side / max(x.shape)
        size = (max(8, round(x.shape[1] * scale)), max(8, round(x.shape[0] * scale)))
        x = cv2.resize(x, size, interpolation=cv2.INTER_AREA)
        y = cv2.resize(y, size, interpolation=cv2.INTER_AREA)
    win = 7
    if min(x.shape) < win:
        raise ValueError("images must be at least 7 pixels on each side")
    x, y = x.astype(np.float64), y.astype(np.float64)

    def mean(z: np.ndarray) -> np.ndarray:
        return cv2.blur(z, (win, win))

    ux, uy = mean(x), mean(y)
    unbias = win * win / (win * win - 1)
    vx = unbias * (mean(x * x) - ux * ux)
    vy = unbias * (mean(y * y) - uy * uy)
    vxy = unbias * (mean(x * y) - ux * uy)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux**2 + uy**2 + c1) * (vx + vy + c2))
    r = win // 2
    return float(s[r:-r, r:-r].mean()) if min(s.shape) > 2 * r else float(s.mean())


def mean_luma(image: np.ndarray) -> float:
    """Average L* level on the 0-255 scale."""
    luma = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 0]
    return float(cv2.mean(luma)[0])


def flicker_index(levels: np.ndarray | list[float]) -> float:
    """Frame-to-frame brightness jitter in percent of the average level.

    RMS second difference of mean luma: it ignores steady fades and reacts to
    back-and-forth changes, which is what the eye reads as flicker. Dividing by
    the average level keeps a brightened clip comparable with its dark source.
    """
    x = np.asarray(levels, dtype=np.float64)
    if x.size < 3:
        return 0.0
    return float(100.0 * np.sqrt(np.mean(np.diff(x, 2) ** 2)) / max(x.mean(), 1.0))
