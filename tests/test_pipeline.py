"""Behavioural tests for the filters, temporal logic, metrics and pipeline."""
import cv2
import numpy as np
import pytest

from video_enhancer import PRESETS, EnhancerConfig, TemporalStabilizer, VideoEnhancer
from video_enhancer.filters import (
    adaptive_median_filter_fast,
    clahe_grid,
    denoise,
    emphasis_mask,
    gamma_lut,
    sharpen_fft,
    sharpen_spatial,
    tone_lut,
)
from video_enhancer.metrics import flicker_index, psnr, ssim
from video_enhancer.synthetic import Degradation
from video_enhancer.temporal import Ema, auto_gamma


def luma(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 0]


# -- colour -----------------------------------------------------------------
@pytest.mark.parametrize("preset", PRESETS)
def test_chrominance_is_bit_exact_in_lab(clean, preset):
    """No stage after denoising may touch A or B."""
    res = VideoEnhancer(PRESETS[preset]).process_frame(clean, trace=True)
    np.testing.assert_array_equal(res.lab[..., 1:], res.lab_reference[..., 1:])


def test_chrominance_survives_bgr_output(clean):
    """BGR output is clipped to its gamut, so a small average shift is unavoidable."""
    res = VideoEnhancer().process_frame(clean, trace=True)
    back = cv2.cvtColor(res.image, cv2.COLOR_BGR2LAB).astype(int)
    drift = np.abs(back - res.lab_reference.astype(int))[..., 1:]
    assert drift.mean() < 1.0
    assert (drift.max(axis=2) > 4).mean() < 0.03


def test_luma_only_denoising_leaves_color_noise(clean, rng):
    """Regression guard for the original design, which filtered L alone."""
    noisy = Degradation("", salt_pepper=0.05).apply(clean, rng)
    cfg = PRESETS["denoise_only"].with_(denoise="amf")
    color = VideoEnhancer(cfg).process_frame(noisy).image
    luma_only = VideoEnhancer(cfg.with_(denoise_scope="luma")).process_frame(noisy).image
    assert psnr(clean, color) > psnr(clean, luma_only) + 8


# -- adaptive median --------------------------------------------------------
def textbook_amf(channel, max_window):
    """Per-pixel reference implementation (Gonzalez & Woods, section 5.3)."""
    half_max = max_window // 2
    padded, out = np.pad(channel, half_max, mode="edge"), channel.copy()
    for r, c in np.ndindex(channel.shape):
        for win in range(3, max_window + 1, 2):
            h = win // 2
            patch = padded[r + half_max - h:r + half_max + h + 1, c + half_max - h:c + half_max + h + 1]
            low, high, med = patch.min(), patch.max(), np.median(patch)
            if low < med < high:
                if not low < channel[r, c] < high:
                    out[r, c] = med
                break
        else:
            out[r, c] = med
    return out


@pytest.mark.parametrize("window", [3, 5, 7])
@pytest.mark.parametrize("density", [0.05, 0.3])
def test_fast_amf_equals_textbook(clean, rng, window, density):
    noisy = Degradation("", salt_pepper=density).apply(clean, rng)[100:150, 60:130, 0]
    np.testing.assert_array_equal(adaptive_median_filter_fast(noisy, window), textbook_amf(noisy, window))


def test_amf_rejects_impulses(clean, rng):
    noisy = Degradation("", salt_pepper=0.1).apply(clean, rng)
    restored = adaptive_median_filter_fast(noisy, 7, threshold=20)
    assert psnr(clean, restored) > psnr(clean, noisy) + 12
    flat = np.full((40, 40), 120, np.uint8)
    flat[10, 10], flat[0, 0], flat[39, 20] = 255, 0, 255
    assert (adaptive_median_filter_fast(flat, 5) == 120).all()


def test_amf_threshold_protects_clean_texture(clean):
    textbook = adaptive_median_filter_fast(clean, 5)
    guarded = adaptive_median_filter_fast(clean, 5, threshold=20)
    assert (guarded != clean).mean() < 0.3 * (textbook != clean).mean()


def test_amf_rejects_bad_input():
    with pytest.raises(ValueError):
        adaptive_median_filter_fast(np.zeros((8, 8), np.uint8), 4)
    with pytest.raises(TypeError):
        adaptive_median_filter_fast(np.zeros((8, 8), np.float32), 3)


@pytest.mark.parametrize("method", ["median", "bilateral", "nlm"])
def test_denoisers_reduce_gaussian_noise(clean, rng, method):
    noisy = Degradation("", gaussian_sigma=12).apply(clean, rng)
    assert ssim(clean, denoise(noisy, EnhancerConfig(denoise=method))) > ssim(clean, noisy) + 0.02


def test_denoise_none_is_a_no_op(clean):
    assert denoise(clean, EnhancerConfig(denoise="none")) is clean


# -- gamma ------------------------------------------------------------------
def test_gamma_direction():
    identity = np.arange(256)
    brighter, darker = gamma_lut(1.8).astype(int), gamma_lut(0.6).astype(int)
    np.testing.assert_array_equal(gamma_lut(1.0), identity)
    assert (brighter >= identity).all() and brighter[64] > 64
    assert (darker <= identity).all() and darker[64] < 64


@pytest.mark.parametrize("gamma,gain", [(0.5, 1.0), (1.1, 1.2), (2.5, 0.8)])
def test_tone_lut_is_monotonic(gamma, gain):
    table = tone_lut(gamma, gain).astype(int)
    assert (np.diff(table) >= 0).all() and table[0] == 0


def test_auto_gamma_ignores_good_exposure_and_lifts_shadows():
    cfg = EnhancerConfig()
    assert auto_gamma(0.5, cfg) == pytest.approx(1.0)
    assert auto_gamma(0.2, cfg) > 1.0 > auto_gamma(0.85, cfg)
    assert auto_gamma(0.0, cfg) == cfg.auto_gamma_max


# -- temporal ---------------------------------------------------------------
def test_ema_matches_closed_form():
    ema, alpha = Ema(0.2), 0.2
    assert ema.update(0.0) == 0.0  # the first sample initialises the state
    values = [ema.update(1.0) for _ in range(10)]
    np.testing.assert_allclose(values, [1 - (1 - alpha) ** (k + 1) for k in range(10)])
    ema.reset()
    assert ema.update(5.0) == 5.0


def test_stabilizer_removes_exposure_jitter(clean, rng):
    base = luma(clean)
    frames = [np.clip(base * (1 + rng.normal(0, 0.04)), 0, 255).astype(np.uint8) for _ in range(40)]
    stabilizer = TemporalStabilizer(EnhancerConfig(auto_gamma=False))
    fixed = []
    for frame in frames:
        tone = stabilizer.update(frame)
        fixed.append(cv2.LUT(frame, tone_lut(tone.gamma, tone.gain)).mean())
    assert flicker_index(fixed) < 0.2 * flicker_index([f.mean() for f in frames])


def test_stabilizer_ignores_a_moving_object(clean):
    """A bright object crossing the shot must not pump the background."""
    base, gains = (luma(clean) * 0.8).astype(np.uint8), []
    stabilizer = TemporalStabilizer(EnhancerConfig())
    for x in range(0, 360, 12):
        frame = base.copy()
        frame[40:200, x:x + 120] = 250
        gains.append(stabilizer.update(frame).gain)
    assert np.ptp(gains) < 0.02


def test_scene_cut_resets_state(clean):
    stabilizer = TemporalStabilizer(EnhancerConfig())
    cuts = [stabilizer.update(f).scene_cut for f in (luma(clean), luma(clean), 255 - luma(clean))]
    assert cuts == [False, False, True]


def test_replayed_tone_reproduces_the_frame(clean):
    enhancer = VideoEnhancer()
    enhancer.process_frame((clean * 0.5).astype(np.uint8))
    live = enhancer.process_frame(clean)
    replay = VideoEnhancer().process_frame(clean, tone=live.tone)
    np.testing.assert_array_equal(live.image, replay.image)


# -- contrast and sharpening ------------------------------------------------
@pytest.mark.parametrize("h,w", [(2160, 3840), (1080, 1920), (1920, 1080), (120, 160), (20, 20)])
def test_clahe_tiles_are_near_square(h, w):
    cols, rows = clahe_grid(h, w)
    assert cols >= 1 and rows >= 1
    if min(h, w) >= 480:
        assert 0.85 < (w / cols) / (h / rows) < 1.18


@pytest.mark.parametrize("shape", [(270, 480), (101, 333), (64, 64), (9, 200)])
def test_fft_sharpening_equals_spatial_unsharp(rng, shape):
    """Two independent implementations of one filter agree, borders included."""
    small = rng.integers(0, 255, (max(2, shape[0] // 8), max(2, shape[1] // 8)), np.uint8)
    image = cv2.resize(small, shape[::-1], interpolation=cv2.INTER_CUBIC)
    a, b = sharpen_fft(image, 0.5), sharpen_spatial(image, 0.5)
    assert cv2.absdiff(a, b).max() <= 2


def test_sharpening_is_isotropic_and_keeps_flat_areas():
    flat = np.full((90, 160), 77, np.uint8)
    np.testing.assert_array_equal(sharpen_fft(flat, 1.0), flat)
    mask = emphasis_mask(1080, 1920, 0.05, 1.0)
    # 0.05 cycles/pixel is row 54 of 1080 and column 96 of 1920.
    assert mask[54, 0] == pytest.approx(mask[0, 96], abs=1e-5)


def test_sharpen_amount_controls_contrast(clean):
    """In the original project.py, min-max scaling cancelled the boost setting."""
    energy = [cv2.Laplacian(sharpen_fft(luma(clean), k), cv2.CV_64F).var() for k in (0, 0.3, 0.9)]
    assert energy[0] < energy[1] < energy[2]


# -- metrics and config -----------------------------------------------------
def test_ssim_matches_scikit_image(clean, rng):
    sk = pytest.importorskip("skimage.metrics")
    noisy = Degradation("", gaussian_sigma=10).apply(clean, rng)
    a, b = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (clean, noisy))
    assert ssim(a, b) == pytest.approx(sk.structural_similarity(a, b, data_range=255), abs=1e-6)
    assert psnr(a, b) == pytest.approx(sk.peak_signal_noise_ratio(a, b, data_range=255), abs=1e-6)


def test_metrics_on_identical_frames(clean):
    assert psnr(clean, clean) == float("inf")
    assert ssim(clean, clean) == pytest.approx(1.0)


def test_flicker_index_ignores_fades():
    assert flicker_index(np.linspace(10, 200, 50)) < 1e-9
    assert flicker_index([100, 110] * 10) > 15


@pytest.mark.parametrize("bad", [{"denoise": "magic"}, {"amf_max_window": 4}, {"gamma": 0},
                                 {"strength": 1.5}, {"ema_alpha": 0}, {"sharpen_cutoff": 0.9}])
def test_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        EnhancerConfig(**bad)


def test_config_round_trip():
    cfg = PRESETS["low_light"]
    assert EnhancerConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError, match="Unknown"):
        EnhancerConfig.from_dict({"gama": 2})


# -- whole pipeline ---------------------------------------------------------
def test_pipeline_recovers_an_underexposed_frame(clean, rng):
    dark = Degradation("", gamma=0.45, gaussian_sigma=3).apply(clean, rng)
    out = VideoEnhancer(PRESETS["low_light"]).process_frame(dark).image
    assert psnr(clean, out) > psnr(clean, dark) + 3
    assert ssim(clean, out) > ssim(clean, dark)


@pytest.mark.parametrize("shape", [(9, 9), (41, 17), (7, 300)])
def test_pipeline_handles_tiny_frames(rng, shape):
    frame = rng.integers(0, 255, (*shape, 3), np.uint8)
    assert VideoEnhancer().process_frame(frame).image.shape == frame.shape


@pytest.mark.parametrize("value", [0, 255])
def test_pipeline_handles_flat_frames(value):
    frame = np.full((60, 80, 3), value, np.uint8)
    out = VideoEnhancer().process_frame(frame).image
    assert np.abs(out.astype(int) - value).max() <= 12


def test_pipeline_does_not_modify_its_input(clean):
    before = clean.copy()
    VideoEnhancer().process_frame(clean)
    np.testing.assert_array_equal(before, clean)


def test_pipeline_rejects_wrong_input():
    with pytest.raises(ValueError):
        VideoEnhancer().process_frame(np.zeros((10, 10), np.uint8))
