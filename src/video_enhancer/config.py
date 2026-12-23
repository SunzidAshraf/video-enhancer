"""Single source of truth for every tunable parameter in the pipeline.

The dashboard, the CLI, the benchmarks and the tests all build an
:class:`EnhancerConfig`; nothing else in the code base holds a default value.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

DENOISE_METHODS = ("amf", "median", "bilateral", "nlm", "none")
DENOISE_SCOPES = ("color", "luma")


@dataclass(frozen=True)
class EnhancerConfig:
    """Validated, immutable pipeline settings.

    Gamma convention (used everywhere): ``out = 255 * (in / 255) ** (1 / gamma)``,
    so **gamma > 1 brightens** and gamma < 1 darkens.
    """

    # -- Stage 1: denoise ---------------------------------------------------
    #: Real footage has sensor and compression grain far more often than impulses,
    #: so an edge-preserving smoother is the default and AMF is the impulse tool.
    denoise: str = "bilateral"
    #: "color" filters B, G and R; "luma" filters L only and leaves colour specks behind.
    denoise_scope: str = "color"
    amf_max_window: int = 5
    #: An extreme pixel is only replaced if it differs from the local median by
    #: more than this many levels. 0 gives the textbook filter.
    amf_threshold: int = 20
    #: Add a second pass and a chroma clean-up for specks that H.264 has smeared
    #: into their neighbours. Costs a little fidelity on uncompressed frames.
    amf_compressed: bool = False
    median_ksize: int = 3
    bilateral_diameter: int = 5
    bilateral_sigma_color: float = 25.0
    bilateral_sigma_space: float = 5.0
    nlm_strength: float = 8.0

    # -- Stage 2: exposure --------------------------------------------------
    gamma: float = 1.0
    #: Derive gamma from scene brightness (multiplied by ``gamma``).
    auto_gamma: bool = True
    #: Median L (0-1) inside this band is considered well exposed and left alone.
    exposure_low: float = 0.38
    exposure_high: float = 0.62
    auto_gamma_min: float = 0.6
    auto_gamma_max: float = 2.5
    #: Cancel global frame-to-frame brightness jitter.
    deflicker: bool = True
    #: EMA weight of the newest frame. Smaller is steadier but slower to adapt.
    ema_alpha: float = 0.08
    #: Mean thumbnail change (levels) that counts as a scene cut and resets state.
    scene_cut_threshold: float = 38.0

    # -- Stage 3: local contrast --------------------------------------------
    clahe: bool = True
    clahe_clip: float = 1.5
    #: Tiles along the short side. The long side gets enough for square tiles.
    clahe_tiles: int = 8
    clahe_min_tile_px: int = 32

    # -- Stage 4: frequency-domain sharpening -------------------------------
    #: k in H = 1 + k * (1 - exp(-D^2 / (2 * D0^2))). 0 disables the stage.
    sharpen_amount: float = 0.3
    #: D0 in cycles/pixel, so the filter is isotropic at any aspect ratio.
    sharpen_cutoff: float = 0.05

    # -- Output mix ---------------------------------------------------------
    #: 0 returns the denoised frame, 1 the fully enhanced frame.
    strength: float = 0.6

    def __post_init__(self) -> None:
        def check(ok: bool, message: str) -> None:
            if not ok:
                raise ValueError(message)

        check(self.denoise in DENOISE_METHODS, f"denoise must be one of {DENOISE_METHODS}")
        check(self.denoise_scope in DENOISE_SCOPES, f"denoise_scope must be one of {DENOISE_SCOPES}")
        for name in ("amf_max_window", "median_ksize"):
            value = getattr(self, name)
            check(value in (3, 5, 7, 9, 11), f"{name} must be an odd number from 3 to 11")
        check(0 <= self.amf_threshold <= 255, "amf_threshold must be in [0, 255]")
        check(self.bilateral_diameter >= 1, "bilateral_diameter must be >= 1")
        check(self.bilateral_sigma_color > 0 and self.bilateral_sigma_space > 0,
              "bilateral sigmas must be > 0")
        check(self.nlm_strength > 0, "nlm_strength must be > 0")
        check(0.1 <= self.gamma <= 5.0, "gamma must be in [0.1, 5]")
        check(0 < self.exposure_low < self.exposure_high < 1,
              "need 0 < exposure_low < exposure_high < 1")
        check(0 < self.auto_gamma_min <= 1 <= self.auto_gamma_max,
              "need 0 < auto_gamma_min <= 1 <= auto_gamma_max")
        check(0 < self.ema_alpha <= 1, "ema_alpha must be in (0, 1]")
        check(self.scene_cut_threshold > 0, "scene_cut_threshold must be > 0")
        check(self.clahe_clip > 0, "clahe_clip must be > 0")
        check(self.clahe_tiles >= 1 and self.clahe_min_tile_px >= 8,
              "clahe_tiles must be >= 1 and clahe_min_tile_px >= 8")
        check(0 <= self.sharpen_amount <= 3, "sharpen_amount must be in [0, 3]")
        check(0.01 <= self.sharpen_cutoff <= 0.5, "sharpen_cutoff must be in [0.01, 0.5]")
        check(0 <= self.strength <= 1, "strength must be in [0, 1]")

    def with_(self, **changes: Any) -> EnhancerConfig:
        """Return a copy with ``changes`` applied (and re-validated)."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EnhancerConfig:
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown setting(s): {', '.join(sorted(unknown))}")
        return cls(**data)


#: Starting points for common footage. ``balanced`` is the default config.
PRESETS: dict[str, EnhancerConfig] = {
    "balanced": EnhancerConfig(),
    "low_light": EnhancerConfig(
        bilateral_diameter=7, bilateral_sigma_color=35.0, exposure_low=0.42,
        auto_gamma_max=3.0, clahe_clip=1.8, sharpen_amount=0.25, strength=1.0,
    ),
    "grainy": EnhancerConfig(
        bilateral_diameter=7, bilateral_sigma_color=45.0, sharpen_amount=0.1,
    ),
    "impulse_noise": EnhancerConfig(
        denoise="amf", amf_compressed=True, clahe_clip=1.2, sharpen_amount=0.2,
    ),
    "denoise_only": EnhancerConfig(
        auto_gamma=False, deflicker=False, clahe=False, sharpen_amount=0.0, strength=1.0,
    ),
}
