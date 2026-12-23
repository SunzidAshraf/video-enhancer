"""Frozen copies of the two original pipelines, kept only as benchmark baselines.

``legacy_app`` reproduces the first dashboard and ``legacy_script`` the first
command-line script. Do not fix them: their flaws are what is being measured.
"""
from __future__ import annotations

import cv2
import numpy as np


def legacy_mask(rows: int, cols: int, boost: float, cutoff: float = 0.05) -> np.ndarray:
    d0 = cutoff * min(rows, cols)
    u = np.fft.fftfreq(rows) * rows
    v = np.fft.fftfreq(cols) * cols
    uu, vv = np.meshgrid(u, v, indexing="ij")
    return (boost * (1.0 - np.exp(-(uu**2 + vv**2) / (2.0 * d0**2)))).astype(np.float32)


def _lut(gamma: float) -> np.ndarray:
    return np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)


def legacy_app(frame: np.ndarray, mask: np.ndarray | None = None, gamma: float = 1.1,
               ksize: int = 3) -> np.ndarray:
    """medianBlur on L, gamma, 8x8 CLAHE, fft2 high-pass at 0.2, 70/30 mix with raw L."""
    mask = legacy_mask(*frame.shape[:2], boost=1.0) if mask is None else mask
    luma, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    raw = luma.copy()
    luma = cv2.LUT(cv2.medianBlur(luma, ksize), _lut(gamma))
    luma = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(luma)
    x = luma.astype(np.float32)
    high = np.real(np.fft.ifft2(np.fft.fft2(x) * mask))
    luma = np.clip(x + 0.2 * high, 0, 255).astype(np.uint8)
    luma = cv2.addWeighted(luma, 0.7, raw, 0.3, 0)
    return cv2.cvtColor(cv2.merge([luma, a, b]), cv2.COLOR_LAB2BGR)


def _legacy_amf(channel: np.ndarray, max_window: int) -> np.ndarray:
    src = channel.astype(np.float32)
    out, todo = src.copy(), np.ones(src.shape, dtype=bool)
    for win in range(3, max_window + 2, 2):
        if not todo.any():
            break
        kernel = np.ones((win, win), np.uint8)
        med = cv2.medianBlur(channel, win).astype(np.float32)
        low, high = cv2.erode(channel, kernel).astype(np.float32), cv2.dilate(channel, kernel).astype(np.float32)
        stage_a = (low < med) & (med < high) & todo
        impulse = ~((low < src) & (src < high))
        out[stage_a & impulse] = med[stage_a & impulse]
        todo[stage_a] = False
    if todo.any():
        out[todo] = cv2.medianBlur(channel, max_window).astype(np.float32)[todo]
    return np.clip(out, 0, 255).astype(np.uint8)


def legacy_script(frame: np.ndarray, mask: np.ndarray | None = None, gamma: float = 1.0,
                  boost: float = 0.0, max_window: int = 3) -> np.ndarray:
    """AMF on L, global equalisation, min-max scaled high-pass, 55/45 mix, as shipped."""
    mask = legacy_mask(*frame.shape[:2], boost=boost) if mask is None else mask
    luma, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    luma = cv2.equalizeHist(cv2.LUT(_legacy_amf(luma, max_window), _lut(gamma)))
    x = luma.astype(np.float32)
    high = np.real(np.fft.ifft2(np.fft.fft2(x) * mask))
    high -= high.min()
    if high.max() > 0:
        high = high / high.max() * 255.0
    luma = np.clip(0.55 * x + 0.45 * high, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([luma, a, b]), cv2.COLOR_LAB2BGR)
