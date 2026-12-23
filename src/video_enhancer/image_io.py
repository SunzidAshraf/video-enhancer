"""Still images: decoding, encoding and one-call enhancement."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import EnhancerConfig
from .pipeline import VideoEnhancer

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
#: Only these decoders run. Pillow would otherwise also try formats such as EPS.
#: JPEG also covers MPO, the multi-picture JPEG some phones write.
_FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "TIFF")
Image.init()  # registers every decoder; without it, formats= fails for WebP and TIFF
#: Roomy enough for the 48 to 50 megapixel photos of current phones.
MAX_PIXELS = 64_000_000


class ImageError(RuntimeError):
    """An image could not be read or written; the message is safe to show to users."""


@dataclass
class Photo:
    """Decoded pixels plus what must survive into the saved file."""

    image: np.ndarray
    alpha: np.ndarray | None = None
    icc_profile: bytes | None = None
    #: True if ``shrink_to`` reduced the resolution.
    shrunk: bool = False
    #: "JPEG", "PNG" or "WEBP": the format the result should be saved in.
    format: str = "JPEG"

    @property
    def suffix(self) -> str:
        return {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[self.format]


def read_photo(source: str | Path | bytes, max_pixels: int = MAX_PIXELS,
               shrink_to: int | None = None) -> Photo:
    """Decode upright 8-bit BGR pixels.

    ``max_pixels`` is checked before decoding. ``shrink_to`` scales larger photos
    down to about that many pixels, which bounds memory on small servers.
    """
    stream = io.BytesIO(source) if isinstance(source, bytes) else Path(source)
    try:
        with Image.open(stream, formats=_FORMATS) as opened:
            if opened.width * opened.height > max_pixels:
                raise ImageError(f"This photo has {opened.width * opened.height / 1e6:.0f} megapixels. "
                                 f"The limit is {max_pixels / 1e6:.0f}.")
            fmt, icc = opened.format, opened.info.get("icc_profile")
            img: Image.Image = opened
            shrunk = bool(shrink_to and img.width * img.height > shrink_to)
            if shrunk and shrink_to:  # before rotating, so only one full-size copy ever exists
                if img.mode in ("P", "1"):
                    img = img.convert("RGBA" if "transparency" in img.info else "RGB")
                ratio = (shrink_to / (img.width * img.height)) ** 0.5
                orientation = img.getexif()
                img = img.resize((round(img.width * ratio), round(img.height * ratio)),
                                 Image.Resampling.LANCZOS)
                img.info["exif"] = orientation.tobytes()
            img = ImageOps.exif_transpose(img)
            if img.mode in ("I;16", "I;16B", "I;16L", "I"):
                wide = np.asarray(img).astype(np.float64)
                img = Image.fromarray(np.clip(wide / 257.0 + 0.5, 0, 255).astype(np.uint8))
            alpha = None
            if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
                rgba = np.asarray(img.convert("RGBA"))
                if rgba[..., 3].min() < 255:
                    alpha = rgba[..., 3].copy()
                rgb = rgba[..., :3]
            else:
                if img.mode == "CMYK":
                    icc = None  # the profile describes ink values, not the RGB we save
                rgb = np.asarray(img.convert("RGB"))
    except ImageError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageError("This photo is too large to open safely.") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageError("This file could not be opened as a photo. Try JPEG or PNG.") from exc
    target = {"JPEG": "JPEG", "MPO": "JPEG", "WEBP": "WEBP"}.get(fmt or "", "PNG")
    return Photo(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), alpha, icc, shrunk, target)


def encode_photo(photo: Photo, quality: int = 95) -> bytes:
    """Encode a photo. Colour profile and transparency are kept.

    EXIF is deliberately not copied: it often holds the place a photo was taken.
    """
    rgb = cv2.cvtColor(photo.image, cv2.COLOR_BGR2RGB)
    if photo.alpha is not None and photo.format != "JPEG":
        rgb = np.dstack([rgb, photo.alpha])
    options: dict[str, Any] = {"icc_profile": photo.icc_profile} if photo.icc_profile else {}
    if photo.format == "JPEG":
        options |= {"quality": quality, "subsampling": 0}
    elif photo.format == "WEBP":
        options |= {"quality": quality}
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, photo.format, **options)
    return out.getvalue()


def enhance_photo(photo: Photo, config: EnhancerConfig | None = None) -> Photo:
    """Run the same pipeline that video frames use, with a fresh temporal state."""
    result = VideoEnhancer(config).process_frame(photo.image).image
    return Photo(result, photo.alpha, photo.icc_profile, photo.shrunk, photo.format)
