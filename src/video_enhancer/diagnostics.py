"""Visual diagnostics: difference heatmap, spectra and histograms."""
from __future__ import annotations

import cv2
import numpy as np


def difference_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Largest absolute change over B, G, R for each pixel, in levels."""
    return cv2.absdiff(a, b).max(axis=2)


def heatmap(diff: np.ndarray, full_scale: int = 64) -> np.ndarray:
    """Colour a difference map with INFERNO on a *fixed* scale.

    Stretching each frame to its own maximum, as the original did, paints a
    one-level change at full intensity and makes frames incomparable.
    """
    scaled = cv2.convertScaleAbs(diff, alpha=255.0 / max(1, full_scale))
    return cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)


def log_spectrum(image: np.ndarray, side: int = 512) -> np.ndarray:
    """Centred log-magnitude spectrum of L, in decades, on a square crop.

    A Hann window suppresses the bright cross that frame borders cause.
    """
    luma = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    h, w = luma.shape
    s = min(h, w, side)
    crop = luma[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    s = min(crop.shape)
    crop = crop[:s, :s]
    win = np.hanning(s).astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fft2((crop - crop.mean()) * win[:, None] * win[None, :]))
    return np.log10(1.0 + np.abs(spectrum))


def spectrum_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two spectra coloured on one shared scale, so they can be compared."""
    sa, sb = log_spectrum(a), log_spectrum(b)
    low, high = np.percentile(sa, 2), max(sa.max(), sb.max())

    def paint(s: np.ndarray) -> np.ndarray:
        unit = np.clip((s - low) / max(high - low, 1e-6), 0, 1)
        return cv2.applyColorMap((unit * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return paint(sa), paint(sb)


def radial_profile(image: np.ndarray, bins: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Mean log magnitude against spatial frequency (cycles/pixel, 0 to 0.5)."""
    s = log_spectrum(image)
    f = np.fft.fftshift(np.fft.fftfreq(s.shape[0]))
    radius = np.hypot(f[:, None], f[None, :])
    edges = np.linspace(0, 0.5, bins + 1)
    which = np.digitize(radius.ravel(), edges) - 1
    keep = (which >= 0) & (which < bins)
    total = np.bincount(which[keep], s.ravel()[keep], bins)
    count = np.maximum(np.bincount(which[keep], minlength=bins), 1)
    return (edges[:-1] + edges[1:]) / 2, total / count


def luma_histogram(image: np.ndarray) -> np.ndarray:
    """Share of pixels (percent) at each of the 256 L levels."""
    luma = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 0]
    counts = cv2.calcHist([luma], [0], None, [256], [0, 256]).ravel()
    return 100.0 * counts / counts.sum()
