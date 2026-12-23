"""Procedural demo footage with a pixel-perfect clean reference.

Everything is drawn in code, so the repository ships no stock video, and the
benchmarks can compare an enhanced frame with the truth it should recover.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import ArrayLike

from .video_io import H264Writer

SHIFT = 4  # cv2 sub-pixel drawing precision
ONE = 1 << SHIFT


def _pts(points: ArrayLike) -> np.ndarray:
    return np.round(np.asarray(points, np.float64) * ONE).astype(np.int32)


def _noise(shape: tuple[int, int], cell: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth value noise in [-1, 1]."""
    h, w = shape
    small = rng.uniform(-1, 1, (max(2, int(h / cell) + 2), max(2, int(w / cell) + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


class HarbourScene:
    """A waterfront at dusk: skyline, signage, a lighthouse, a ferry and water.

    It is built to exercise the pipeline: smooth sky (banding, noise), fine
    masonry and lettering (sharpening), deep shadow (exposure), a moving
    subject (temporal logic) and saturated lights (colour preservation).
    """

    def __init__(self, width: int = 960, height: int = 540, seed: int = 7) -> None:
        self.w, self.h = width, height
        self.u = height / 540.0
        self.rng = np.random.default_rng(seed)
        self.pano_w = int(width * 1.18)
        self.horizon = int(height * 0.62)
        self._static = self._paint_static()

    # -- painting -----------------------------------------------------------
    def _sky(self) -> np.ndarray:
        h, w = self.horizon, self.pano_w
        stops = [0.0, 0.45, 0.8, 1.0]
        colors = np.array([[128, 84, 46], [168, 128, 104], [150, 174, 224], [130, 196, 244]], np.float32)
        t = np.linspace(0, 1, h)
        column = np.stack([np.interp(t, stops, colors[:, c]) for c in range(3)], axis=1)
        sky = np.repeat(column[:, None, :], w, axis=1).astype(np.float32)
        cloud = np.sum([_noise((h, w), 180 * self.u / 2**k, self.rng) / 2**k for k in range(5)], axis=0)
        stretch = cv2.resize(cloud[:, : max(2, w // 4)], (w, h), interpolation=cv2.INTER_CUBIC)
        mask = np.clip((stretch - 0.1) * 1.6, 0, 1)[..., None] * 0.6
        lit = np.array([206, 214, 246], np.float32) * np.linspace(0.75, 1.0, h)[:, None, None]
        return sky * (1 - mask) + lit * mask

    def _building(self, img: np.ndarray, x: int, width: int, height: int, tone: tuple) -> None:
        u, rng, base = self.u, self.rng, self.horizon
        top = base - height
        face = np.full((height, width, 3), tone, np.float32)
        step = max(3, round(5 * u))
        for j, y in enumerate(range(0, height, step)):  # masonry courses
            face[y:y + 1] *= 0.80
            offset = (j % 2) * step
            face[y:y + step, offset::step * 2] *= 0.88
        face *= np.linspace(1.10, 0.78, width, dtype=np.float32)[None, :, None]
        face += rng.normal(0, 2.0, (height, width, 1)).astype(np.float32)
        ww, wh = max(4, round(8 * u)), max(6, round(13 * u))
        gx, gy = round(18 * u), round(26 * u)
        for y in range(round(16 * u), height - wh - round(10 * u), gy):
            for wx in range(round(10 * u), width - ww - round(6 * u), gx):
                lit = rng.random() < 0.42
                color = (np.array([112, 196, 250]) * rng.uniform(0.75, 1.0) if lit
                         else np.array([74, 62, 54]) * rng.uniform(0.8, 1.2))
                face[y - 1:y + wh + 1, wx - 1:wx + ww + 1] *= 0.55
                face[y:y + wh, wx:wx + ww] = color
                face[y:y + wh, wx + ww // 2] *= 0.5
                face[y + wh // 2, wx:wx + ww] *= 0.5
        x0, x1 = max(0, x), min(self.pano_w, x + width)
        if x1 > x0 and top >= 0:
            img[top:base, x0:x1] = face[:, x0 - x:x1 - x]
            cv2.rectangle(img, (x0, top - round(4 * u)), (x1 - 1, top), tuple(c * 0.62 for c in tone), -1)

    def _sign(self, img: np.ndarray, text: str, x: int, y: int, scale: float, bg: tuple, fg: tuple) -> None:
        s, t = scale * self.u, max(1, round(2 * self.u))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, s, t)
        p = round(9 * self.u)
        cv2.rectangle(img, (x, y), (x + tw + 2 * p, y + th + 2 * p), bg, -1)
        cv2.rectangle(img, (x, y), (x + tw + 2 * p, y + th + 2 * p), fg, max(1, t // 2), cv2.LINE_AA)
        cv2.putText(img, text, (x + p, y + th + p), cv2.FONT_HERSHEY_DUPLEX, s, fg, t, cv2.LINE_AA)

    def _lighthouse(self, img: np.ndarray, x: float) -> None:
        u, base = self.u, self.horizon + 8 * self.u
        H, bw, tw = 250 * u, 27 * u, 17 * u
        for k in range(7):
            a, b = k / 7, (k + 1) / 7
            wa, wb = bw + (tw - bw) * a, bw + (tw - bw) * b
            color = (70, 66, 196) if k % 2 == 0 else (226, 232, 238)
            quad = [[x - wa, base - H * a], [x + wa, base - H * a], [x + wb, base - H * b], [x - wb, base - H * b]]
            cv2.fillPoly(img, [_pts(quad)], color, cv2.LINE_AA, SHIFT)
            shade = [[x + wa * .3, base - H * a], [x + wa, base - H * a], [x + wb, base - H * b], [x + wb * .3, base - H * b]]
            cv2.fillPoly(img, [_pts(shade)], tuple(c * 0.72 for c in color), cv2.LINE_AA, SHIFT)
        top = base - H
        cv2.rectangle(img, _pts([x - 24 * u, top - 6 * u]), _pts([x + 24 * u, top]), (58, 52, 50), -1, cv2.LINE_AA, SHIFT)
        cv2.rectangle(img, _pts([x - 12 * u, top - 34 * u]), _pts([x + 12 * u, top - 6 * u]), (150, 226, 255), -1, cv2.LINE_AA, SHIFT)
        for dx in (-12, -4, 4, 12):
            cv2.line(img, _pts([x + dx * u, top - 34 * u]), _pts([x + dx * u, top - 6 * u]), (58, 52, 50), max(1, round(1.5 * u)), cv2.LINE_AA, SHIFT)
        cv2.fillPoly(img, [_pts([[x - 18 * u, top - 34 * u], [x + 18 * u, top - 34 * u], [x, top - 54 * u]])], (52, 48, 168), cv2.LINE_AA, SHIFT)

    def _paint_static(self) -> np.ndarray:
        u, W = self.u, self.pano_w
        img = np.zeros((self.h, W, 3), np.float32)
        img[: self.horizon] = self._sky()
        hills = self.horizon - (46 + 30 * _noise((1, W), 210 * u, self.rng)[0] + 5 * _noise((1, W), 22 * u, self.rng)[0]) * u
        poly = np.vstack([np.stack([np.arange(W), hills], 1), [[W, self.horizon], [0, self.horizon]]])
        cv2.fillPoly(img, [_pts(poly)], (136, 116, 104), cv2.LINE_AA, SHIFT)
        tones = [(92, 112, 158), (118, 122, 128), (84, 100, 126), (124, 138, 160), (98, 92, 94), (88, 116, 172), (116, 126, 144)]
        x, k = int(-20 * u), 0
        while x < W * 0.70:
            width = int(self.rng.uniform(86, 138) * u)
            self._building(img, x, width, int(self.rng.uniform(112, 226) * u), tones[k % len(tones)])
            x, k = x + width + int(self.rng.uniform(0, 5) * u), k + 1
        img = np.clip(np.rint(img), 0, 255).astype(np.uint8)  # text and AA drawing need uint8
        self._sign(img, "HARBOUR HOTEL", int(150 * u), int(self.horizon - 92 * u), 0.62, (44, 40, 38), (120, 214, 255))
        self._sign(img, "FISH MARKET", int(474 * u), int(self.horizon - 64 * u), 0.5, (128, 74, 26), (244, 240, 236))
        self._lighthouse(img, 930 * u)
        cv2.rectangle(img, (0, self.horizon - round(7 * u)), (W, self.horizon + round(3 * u)), (74, 78, 84), -1)
        for px in range(0, W, max(6, round(34 * u))):  # quay posts
            cv2.rectangle(img, (px, self.horizon - round(16 * u)), (px + round(4 * u), self.horizon), (48, 50, 54), -1)
        return img

    def _water(self, upper: np.ndarray, t: float) -> np.ndarray:
        rows, w, u = self.h - self.horizon, upper.shape[1], self.u
        y = np.arange(rows, dtype=np.float32)[:, None]
        x = np.arange(w, dtype=np.float32)[None, :]
        depth = y / rows
        amp = (1.5 + 9 * depth) * u
        wave = (np.sin(y / (2.2 + 9 * depth) / u + 2.3 * t + 0.011 * x / u)
                + 0.6 * np.sin(0.045 * x / u - 1.7 * t + y * 0.31 / u))
        src_y = np.clip(self.horizon - 1 - y * 1.45 + amp * wave * 0.8, 0, self.horizon - 1).astype(np.float32)
        src_x = np.clip(x + amp * 0.7 * wave, 0, w - 1).astype(np.float32)
        mirror = cv2.remap(upper, np.broadcast_to(src_x, (rows, w)).copy(), np.broadcast_to(src_y, (rows, w)).copy(), cv2.INTER_LINEAR)
        tint = np.array([112, 88, 62], np.float32)
        k = (0.36 + 0.28 * depth)[..., None]
        water = mirror * (1 - k) + tint * k
        glint = np.clip(wave - 1.12, 0, 1)[..., None] * 70 * (1 - 0.4 * depth[..., None])
        return np.clip(np.rint(water + glint), 0, 255).astype(np.uint8)

    def _ferry(self, img: np.ndarray, x: float, y: float) -> None:
        u = self.u

        def P(points: list[tuple[float, float]]) -> np.ndarray:
            return _pts([[x + a * u, y + b * u] for a, b in points])
        cv2.fillPoly(img, [P([(0, 0), (190, 0), (174, 30), (18, 30)])], (64, 44, 36), cv2.LINE_AA, SHIFT)
        cv2.fillPoly(img, [P([(2, 6), (188, 6), (186, 11), (5, 11)])], (62, 72, 214), cv2.LINE_AA, SHIFT)
        cv2.fillPoly(img, [P([(26, -26), (156, -26), (162, 0), (22, 0)])], (232, 236, 240), cv2.LINE_AA, SHIFT)
        cv2.fillPoly(img, [P([(96, -46), (140, -46), (146, -26), (92, -26)])], (214, 220, 226), cv2.LINE_AA, SHIFT)
        cv2.fillPoly(img, [P([(56, -56), (74, -56), (76, -26), (54, -26)])], (48, 124, 238), cv2.LINE_AA, SHIFT)
        for i in range(8):
            cv2.fillPoly(img, [P([(34 + 15 * i, -19), (44 + 15 * i, -19), (44 + 15 * i, -8), (34 + 15 * i, -8)])], (104, 190, 246), cv2.LINE_AA, SHIFT)
        cv2.putText(img, "MERIDIAN", tuple(int(v) for v in (x + 46 * u, y + 24 * u)), cv2.FONT_HERSHEY_DUPLEX, 0.42 * u, (226, 230, 234), max(1, round(u)), cv2.LINE_AA)

    def frame(self, t: float, duration: float = 5.0) -> np.ndarray:
        """Render the clean frame at ``t`` seconds."""
        p = t / duration
        pan = (0.5 - 0.5 * np.cos(np.pi * min(max(p, 0), 1))) * (self.pano_w - self.w - 2)
        shift = np.array([[1, 0, -pan], [0, 1, 0]], np.float32)
        view = cv2.warpAffine(self._static, shift, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        view[self.horizon:] = self._water(view[: self.horizon], t)
        self._ferry(view, (90 + 430 * p) * self.u, self.horizon + (52 + 1.6 * np.sin(2.1 * t)) * self.u)
        return view


# --------------------------------------------------------------------------
# Degradations
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Degradation:
    """Controlled damage applied in capture order: blur, exposure, noise, impulses."""

    label: str
    blur_sigma: float = 0.0
    #: Gamma applied to the clean frame; below 1 darkens, as in the pipeline.
    gamma: float = 1.0
    contrast: float = 1.0
    gaussian_sigma: float = 0.0
    salt_pepper: float = 0.0
    #: Standard deviation of the random per-frame exposure error.
    flicker: float = 0.0

    def apply(self, clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = clean
        if self.blur_sigma:
            x = cv2.GaussianBlur(x, (0, 0), self.blur_sigma)
        exposure = 1.0 + (float(np.clip(rng.normal(), -2, 2)) * self.flicker if self.flicker else 0.0)
        levels = np.arange(256) / 255.0
        levels = 0.5 + (levels ** (1 / self.gamma) - 0.5) * self.contrast
        x = cv2.LUT(x, np.clip(np.rint(255 * levels * exposure), 0, 255).astype(np.uint8))
        if self.gaussian_sigma:
            x = np.clip(np.rint(x + rng.normal(0, self.gaussian_sigma, x.shape)), 0, 255).astype(np.uint8)
        if self.salt_pepper:
            x = x.copy() if x is clean else x
            draw = rng.random(x.shape)
            x[draw < self.salt_pepper / 2] = 0
            x[draw > 1 - self.salt_pepper / 2] = 255
        return x


DEMOS: dict[str, Degradation] = {
    "Underexposed at dusk": Degradation("Underexposed at dusk", gamma=0.45, gaussian_sigma=3.0),
    "Faulty sensor": Degradation("Faulty sensor", salt_pepper=0.05, contrast=0.85),
    "Flickering exposure": Degradation("Flickering exposure", flicker=0.07, gamma=0.8, gaussian_sigma=2.0),
}
#: The preset that suits each demo clip.
DEMO_PRESETS = {"Underexposed at dusk": "low_light", "Faulty sensor": "impulse_noise",
                "Flickering exposure": "balanced"}


def demo_frames(degradation: Degradation, *, width: int = 960, height: int = 540, fps: float = 24.0,
                seconds: float = 5.0, seed: int = 7) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(clean, degraded)`` frame pairs."""
    scene, rng = HarbourScene(width, height, seed), np.random.default_rng(seed + 1)
    for i in range(round(seconds * fps)):
        clean = scene.frame(i / fps, seconds)
        yield clean, degradation.apply(clean, rng)


def write_demo(name: str, path: str | Path, **kwargs: Any) -> Path:
    """Render the named demo clip to an MP4."""
    path, fps = Path(path), kwargs.get("fps", 24.0)
    writer = None
    for _, degraded in demo_frames(DEMOS[name], **kwargs):
        if writer is None:
            writer = H264Writer(path, (degraded.shape[1], degraded.shape[0]), fps, crf=14)
        writer.write(degraded)
    if writer:
        writer.close()
    return path
