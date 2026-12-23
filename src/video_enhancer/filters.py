"""Stateless image operators. Every function takes and returns ``uint8`` arrays."""
from __future__ import annotations

import math
import os
import sys
from functools import lru_cache

import cv2
import numpy as np
import scipy.fft as sfft

from .config import EnhancerConfig


def available_workers(limit: int = 4) -> int:
    """CPU threads this process may really use (containers often report the host's)."""
    if sys.platform == "linux":
        count = len(os.sched_getaffinity(0))
    else:  # Windows and macOS have no affinity call
        count = os.cpu_count() or 1
    return max(1, min(limit, count))


WORKERS = available_workers()


# --------------------------------------------------------------------------
# Denoising
# --------------------------------------------------------------------------
def adaptive_median_filter_fast(image: np.ndarray, max_window: int = 5,
                                threshold: int = 0) -> np.ndarray:
    """Vectorised adaptive median filter (Hwang & Haddad, 1995).

    Local minimum and maximum come from morphological erosion and dilation, so
    no Python loop runs over pixels. Accepts one- or three-channel ``uint8``
    input; channels are filtered independently.

    With ``threshold=0`` the result equals the textbook per-pixel algorithm with
    replicated borders. A positive threshold additionally keeps extreme pixels
    that lie within ``threshold`` levels of the local median. Real texture is
    full of such mild extremes; impulses are not.
    """
    if max_window % 2 == 0 or max_window < 3:
        raise ValueError("max_window must be an odd number >= 3")
    if image.dtype != np.uint8:
        raise TypeError("adaptive_median_filter_fast expects uint8 input")

    src = np.ascontiguousarray(image)
    out, z_med = src.copy(), src
    undecided = np.full(src.shape, 255, np.uint8)

    # Masks are uint8 0/255 so that every step stays inside SIMD OpenCV calls.
    for win in range(3, max_window + 1, 2):
        kernel = np.ones((win, win), np.uint8)
        z_med = cv2.medianBlur(src, win)
        z_min = cv2.erode(src, kernel, borderType=cv2.BORDER_REPLICATE)
        z_max = cv2.dilate(src, kernel, borderType=cv2.BORDER_REPLICATE)

        # Stage A: the median is not itself an impulse.
        stage_a = _between(z_min, z_med, z_max)
        cv2.bitwise_and(stage_a, undecided, dst=stage_a)
        # Stage B: the pixel sits on a local extreme, so replace it.
        keep = cv2.bitwise_or(_between(z_min, src, z_max), cv2.bitwise_not(stage_a))
        out = _select(keep, out, z_med)
        cv2.bitwise_and(undecided, cv2.bitwise_not(stage_a), dst=undecided)
        if not undecided.any():
            break
    else:
        # Largest window reached without a trustworthy median: use it anyway.
        out = _select(undecided, z_med, out)

    if threshold > 0:
        large = cv2.compare(cv2.absdiff(src, out), np.full(src.shape, threshold, np.uint8), cv2.CMP_GT)
        out = _select(large, out, src)
    return out


def _between(low: np.ndarray, x: np.ndarray, high: np.ndarray) -> np.ndarray:
    return cv2.bitwise_and(cv2.compare(x, low, cv2.CMP_GT), cv2.compare(high, x, cv2.CMP_GT))


def _select(mask: np.ndarray, if_set: np.ndarray, if_clear: np.ndarray) -> np.ndarray:
    return cv2.bitwise_or(cv2.bitwise_and(if_set, mask),
                          cv2.bitwise_and(if_clear, cv2.bitwise_not(mask)))


def clean_subsampled_chroma(image: np.ndarray) -> np.ndarray:
    """Remove colour specks at the half resolution where 4:2:0 video stores chroma.

    Subsampling turns a one-pixel colour impulse into a soft 2x2 blob, which a
    small median at full resolution cannot see. L is left untouched.
    """
    h, w = image.shape[:2]
    if min(h, w) < 8:
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    half = cv2.resize(lab, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    smooth = cv2.resize(cv2.medianBlur(half, 3), (w, h), interpolation=cv2.INTER_LINEAR)
    cv2.insertChannel(cv2.extractChannel(lab, 0), smooth, 0)
    return cv2.cvtColor(smooth, cv2.COLOR_LAB2BGR)


def denoise(image: np.ndarray, cfg: EnhancerConfig) -> np.ndarray:
    """Apply the configured denoiser to a BGR frame or a single channel."""
    if cfg.denoise == "none":
        return image
    if cfg.denoise == "amf":
        out = adaptive_median_filter_fast(image, cfg.amf_max_window, cfg.amf_threshold)
        if cfg.amf_compressed:
            out = adaptive_median_filter_fast(out, cfg.amf_max_window, cfg.amf_threshold)
            out = clean_subsampled_chroma(out) if out.ndim == 3 else out
        return out
    if cfg.denoise == "median":
        return cv2.medianBlur(image, cfg.median_ksize)
    if cfg.denoise == "bilateral":
        return cv2.bilateralFilter(image, cfg.bilateral_diameter,
                                   cfg.bilateral_sigma_color, cfg.bilateral_sigma_space)
    if image.ndim == 3:
        return cv2.fastNlMeansDenoisingColored(image, None, cfg.nlm_strength,
                                               cfg.nlm_strength, 5, 15)
    return cv2.fastNlMeansDenoising(image, None, cfg.nlm_strength, 5, 15)


# --------------------------------------------------------------------------
# Exposure
# --------------------------------------------------------------------------
def tone_lut(gamma: float, gain: float = 1.0) -> np.ndarray:
    """256-entry table for ``out = 255 * (gain * in / 255) ** (1 / gamma)``.

    gamma > 1 brightens, gamma < 1 darkens, gamma = gain = 1 is the identity.
    Values are rounded; the original code truncated them, which darkened
    more than half of all levels by one.
    """
    if gamma <= 0 or gain <= 0:
        raise ValueError("gamma and gain must be > 0")
    x = np.clip(np.arange(256, dtype=np.float64) * gain / 255.0, 0.0, 1.0)
    return np.rint(255.0 * x ** (1.0 / gamma)).astype(np.uint8)


def gamma_lut(gamma: float) -> np.ndarray:
    """Pure power-law table; see :func:`tone_lut`."""
    return tone_lut(gamma)


# --------------------------------------------------------------------------
# Local contrast
# --------------------------------------------------------------------------
def clahe_grid(height: int, width: int, tiles: int = 8, min_tile_px: int = 32) -> tuple[int, int]:
    """Return ``(columns, rows)`` giving near-square tiles.

    OpenCV's ``tileGridSize`` is a tile *count*, so a fixed 8x8 grid already
    scales with resolution. What it gets wrong is shape (16:9 tiles on 16:9
    video) and tiny frames, where tiles hold too few pixels for a stable
    histogram. This fixes both.
    """
    tile = max(min(height, width) / tiles, min_tile_px)
    return max(1, round(width / tile)), max(1, round(height / tile))


def apply_clahe(channel: np.ndarray, clip: float = 1.5, tiles: int = 8,
                min_tile_px: int = 32) -> np.ndarray:
    # Built per call: cv2.CLAHE keeps internal buffers and is not thread-safe.
    grid = clahe_grid(channel.shape[0], channel.shape[1], tiles, min_tile_px)
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(channel)


# --------------------------------------------------------------------------
# Frequency-domain sharpening
# --------------------------------------------------------------------------
@lru_cache(maxsize=8)
def emphasis_mask(rows: int, cols: int, cutoff: float, amount: float) -> np.ndarray:
    """Half-spectrum high-frequency-emphasis mask, cached per shape.

    ``H(u, v) = 1 + amount * (1 - exp(-D^2 / (2 * cutoff^2)))`` where D is in
    cycles/pixel on both axes. Measuring D in raw DFT indices, as the original
    code did, stretches the filter along the long side of the frame.
    """
    fy = sfft.fftfreq(rows).astype(np.float32)[:, None]
    fx = sfft.rfftfreq(cols).astype(np.float32)[None, :]
    mask = 1.0 + amount * (1.0 - np.exp(-(fy**2 + fx**2) / (2.0 * cutoff**2)))
    mask = mask.astype(np.float32)
    mask.setflags(write=False)
    return mask


def equivalent_sigma(cutoff: float) -> float:
    """Spatial Gaussian sigma (pixels) matching a frequency cutoff in cycles/pixel."""
    return 1.0 / (2.0 * math.pi * cutoff)


def sharpen_fft(channel: np.ndarray, amount: float = 0.35, cutoff: float = 0.05,
                workers: int | None = None) -> np.ndarray:
    """Sharpen with one real FFT round trip.

    The frame is reflect-padded by three sigma, because the DFT treats an image
    as periodic and would otherwise bleed opposite edges into each other. The
    padded size is then rounded up to a length the FFT handles quickly.
    """
    if amount <= 0:
        return channel
    workers = workers or WORKERS
    h, w = channel.shape[:2]
    pad = min(math.ceil(3 * equivalent_sigma(cutoff)), h - 1, w - 1)
    ph = sfft.next_fast_len(h + 2 * pad, real=True)
    pw = sfft.next_fast_len(w + 2 * pad, real=True)
    bottom, right = ph - h - pad, pw - w - pad
    # BORDER_REFLECT tolerates pads larger than the image, unlike numpy's reflect.
    padded = cv2.copyMakeBorder(channel, pad, bottom, pad, right, cv2.BORDER_REFLECT)

    spectrum = sfft.rfft2(padded.astype(np.float32), workers=workers)
    spectrum *= emphasis_mask(ph, pw, float(cutoff), float(amount))
    result = sfft.irfft2(spectrum, s=(ph, pw), workers=workers, overwrite_x=True)
    result = np.ascontiguousarray(result[pad:pad + h, pad:pad + w])
    return cv2.convertScaleAbs(cv2.max(result, 0.0))


def sharpen_spatial(channel: np.ndarray, amount: float = 0.35,
                    cutoff: float = 0.05) -> np.ndarray:
    """Unsharp mask that is mathematically equivalent to :func:`sharpen_fft`.

    Kept as an independent check on the FFT path and as a benchmark baseline.
    """
    x = channel.astype(np.float32)
    blur = cv2.GaussianBlur(x, (0, 0), equivalent_sigma(cutoff), borderType=cv2.BORDER_REFLECT)
    return cv2.convertScaleAbs(cv2.max(cv2.addWeighted(x, 1 + amount, blur, -amount, 0), 0.0))


def sharpen_live(channel: np.ndarray, amount: float = 0.35, cutoff: float = 0.05) -> np.ndarray:
    """The same sharpening in whole numbers: several times faster, and within one level of the others."""
    if amount <= 0:
        return channel
    blur = cv2.GaussianBlur(channel, (0, 0), equivalent_sigma(cutoff), borderType=cv2.BORDER_REFLECT)
    return cv2.addWeighted(channel, 1 + amount, blur, -amount, 0)
