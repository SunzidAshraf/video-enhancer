"""Web app: add a photo or video, compare, download.

Run with:  streamlit run app/dashboard.py
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "src", ROOT / "app"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import details
import storage
import viewer

from video_enhancer import (
    PRESETS,
    EnhancerConfig,
    ImageError,
    Photo,
    Tone,
    VideoEnhancer,
    VideoError,
    VideoResult,
    diagnose,
    encode_photo,
    enhance_photo,
    probe,
    process_video,
    read_photo,
)
from video_enhancer.image_io import IMAGE_SUFFIXES
from video_enhancer.synthetic import DEMOS, HarbourScene, write_demo
from video_enhancer.video_io import VideoInfo, fit_size, grab_frame, measure_flicker, sample_frames

logger = logging.getLogger("enhancer.app")

MAX_CLIP_SECONDS = float(os.environ.get("MAX_CLIP_SECONDS", 30))
MAX_VIDEO_HEIGHT = int(os.environ.get("MAX_VIDEO_HEIGHT", 1080))
MAX_PHOTO_PIXELS = int(float(os.environ.get("MAX_PHOTO_MEGAPIXELS", 16)) * 1e6)
SYNC_PLAYER_LIMIT = 24 * 1024 * 1024  # bytes embedded in the page before falling back
VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")

#: Choices shown to the user, mapped to presets. "Auto" follows the diagnosis.
FIXES: dict[str, str | None] = {"Auto": None, "Too dark": "low_light", "Grainy": "grainy", "Specks": "impulse_noise",
         "Dull": "balanced", "Only remove noise": "denoise_only"}
#: Sample label, demo clip it comes from, and whether it is a photo or a video.
SAMPLES = (("Dark photo", "Underexposed at dusk", "photo"), ("Speckled video", "Faulty sensor", "video"),
           ("Flickering video", "Flickering exposure", "video"))
CONTROLS = ("denoise", "denoise_scope", "amf_max_window", "amf_compressed", "bilateral_sigma_color",
            "nlm_strength", "median_ksize", "auto_gamma", "gamma", "deflicker", "clahe", "clahe_clip",
            "sharpen_amount", "strength")

STYLE = """<style>
  .block-container { padding-top: 4rem; padding-bottom: 4rem; max-width: 1320px; }
  h1 { font-stretch: 118%; font-weight: 600 !important; letter-spacing: -0.01em;
       font-size: clamp(1.6rem, 3.4vw, 2.3rem) !important; }
  h2, h3 { font-stretch: 110%; font-weight: 600 !important; }
  .ramp { display: flex; align-items: center; gap: 10px; color: #b5b5b5; font-size: .875rem; }
  .ramp i { flex: 0 1 320px; height: 10px; border-radius: 2px;
            background: linear-gradient(90deg, #000004, #420a68, #932667, #dd513a, #fca50a, #fcffa4); }
</style>"""


# --------------------------------------------------------------------------
# Opening a file
# --------------------------------------------------------------------------
class OpenError(RuntimeError):
    """A file was refused; the message is shown to the user."""


def load_preset(name: str) -> None:
    for field in CONTROLS:
        st.session_state[f"cfg_{field}"] = getattr(PRESETS[name], field)


def open_file(name: str, write: Callable[[Path], object]) -> None:
    """Store a new file, measure it and choose a matching preset."""
    suffix = Path(name).suffix.lower()
    kind = "photo" if suffix in IMAGE_SUFFIXES else "video"
    storage.clear_session_files()
    path = storage.session_dir() / f"source-{uuid.uuid4().hex}{suffix}"
    write(path)
    notice, flicker = None, 0.0
    try:
        if kind == "photo":
            photo = read_photo(path, shrink_to=MAX_PHOTO_PIXELS)
            samples = [photo.image]
            if photo.shrunk:
                h, w = photo.image.shape[:2]
                notice = f"This photo was very large, so it was scaled to {w} x {h}."
            # Decoded pixels reload much faster than the original file.
            np.save(path.with_suffix(".npy"), photo.image)
            st.session_state.photo = Photo(np.empty((0, 0, 3), np.uint8), photo.alpha,
                                           photo.icc_profile, photo.shrunk, photo.format)
        else:
            samples, flicker = sample_frames(path), measure_flicker(path)
    except (VideoError, ImageError) as exc:
        path.unlink(missing_ok=True)
        raise OpenError(str(exc)) from exc
    found = diagnose(samples, flicker)
    # Only safe characters reach the download's file name.
    stem = re.sub(r"[^\w\- ]+", "_", Path(name).stem).strip()[:60] or "file"
    st.session_state.source = {"id": uuid.uuid4().hex, "path": path, "kind": kind, "stem": stem}
    st.session_state.diagnosis, st.session_state.notice = found, notice
    st.session_state.fix = "Auto"
    st.session_state.pop("result", None)
    load_preset(found.preset)
    logger.info("opened %s, %.1f MB, preset %s", kind, path.stat().st_size / 1e6, found.preset)


def close_file() -> None:
    storage.clear_session_files()
    for key in ("source", "result", "photo", "diagnosis", "notice", "details"):
        st.session_state.pop(key, None)
    st.session_state.upload_round = st.session_state.get("upload_round", 0) + 1


@st.cache_data(show_spinner=False)
def sample_bytes(demo: str, kind: str) -> bytes:
    """Samples are generated and hold no user data, so all visitors share them."""
    if kind == "photo":
        dirty = DEMOS[demo].apply(HarbourScene(1440, 810).frame(2.0), np.random.default_rng(1))
        return encode_photo(Photo(dirty, format="JPEG"))
    with tempfile.TemporaryDirectory() as tmp:
        return write_demo(demo, Path(tmp) / "demo.mp4").read_bytes()


@st.cache_data(show_spinner=False)
def sample_thumbnail(demo: str) -> np.ndarray:
    """Half damaged, half enhanced, so the thumbnail shows what the app does."""
    dirty = DEMOS[demo].apply(HarbourScene(640, 360).frame(2.0), np.random.default_rng(1))
    out = VideoEnhancer(PRESETS[diagnose(dirty).preset]).process_frame(dirty).image
    out[:, :320] = dirty[:, :320]
    out[:, 319:321] = 236
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def page_start() -> None:
    st.html("<style>[data-testid='stElementToolbar'] { display: none; }</style>")  # no zoom on thumbnails
    _, middle, _ = st.columns([1, 4, 1])
    with middle:
        st.title("Fix dark, noisy or dull photos and videos")
        st.write("Add a file and see the result straight away. It is free and there is no sign-up.")
        upload = st.file_uploader(
            "Photo or video", type=[s[1:] for s in (*IMAGE_SUFFIXES, *VIDEO_SUFFIXES)],
            key=f"upload_{st.session_state.get('upload_round', 0)}", label_visibility="collapsed")
        st.caption("Your files are private to you and are deleted after two hours without use, "
                   "or at once when you choose another file.")
        status = st.empty()
        picked = None
        st.subheader("No file at hand? Try a sample")
        for column, (label, demo, kind) in zip(st.columns(3), SAMPLES, strict=True):
            column.image(sample_thumbnail(demo), width="stretch", alt=f"{label}, before and after")
            if column.button(label, width="stretch", key=f"sample_{label}"):
                picked = (label, demo, kind)

        if upload is None and picked is None:
            return
        with status, st.spinner("Opening your file..." if upload and not picked else "Preparing the sample..."):
            try:
                if picked:
                    label, demo, kind = picked
                    data = sample_bytes(demo, kind)
                    open_file(f"{label}.{'jpg' if kind == 'photo' else 'mp4'}", lambda p: p.write_bytes(data))
                elif upload is not None:
                    def save(path: Path) -> None:
                        upload.seek(0)
                        with path.open("wb") as fh:
                            shutil.copyfileobj(upload, fh, 1 << 20)
                    open_file(upload.name, save)
            except OpenError as exc:
                status.error(str(exc))
                return
        st.rerun()


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
def on_fix_change() -> None:
    load_preset(FIXES[st.session_state.fix] or st.session_state.diagnosis.preset)


def basic_settings() -> None:
    st.pills("What should be fixed?", list(FIXES), key="fix", required=True, wrap=True, on_change=on_fix_change)
    if st.session_state.fix == "Auto":
        st.caption(st.session_state.diagnosis.summary)
    st.slider("Strength", 0.0, 1.0, step=0.05, key="cfg_strength", format="percent",
              help="At 0% only noise is removed. At 100% brightness, contrast and sharpness change fully.")


def advanced_settings(kind: str) -> None:
    def key(field: str) -> str:
        return f"cfg_{field}"
    one, two, three = st.columns(3, gap="large")
    with one:
        st.markdown("**Noise**")
        method = st.selectbox("Method", [*details.DENOISE_LABELS], key=key("denoise"),
                              format_func=lambda m: details.DENOISE_LABELS[m])
        if method == "amf":
            st.select_slider("Largest window", [3, 5, 7, 9], key=key("amf_max_window"),
                             help="Larger windows clear denser specks but take longer.")
            st.toggle("Clean smeared specks", key=key("amf_compressed"),
                      help="Adds a second pass for specks that compression has blurred. Slower.")
        elif method == "bilateral":
            st.slider("Smoothing", 5.0, 80.0, step=5.0, key=key("bilateral_sigma_color"))
        elif method == "nlm":
            st.slider("Smoothing", 2.0, 20.0, step=1.0, key=key("nlm_strength"))
        elif method == "median":
            st.select_slider("Window", [3, 5, 7], key=key("median_ksize"))
        if method != "none":
            st.radio("Apply to", ["color", "luma"], key=key("denoise_scope"), horizontal=True,
                     format_func=lambda s: "Colour" if s == "color" else "Brightness only")
    with two:
        st.markdown("**Brightness**")
        st.toggle("Correct automatically", key=key("auto_gamma"))
        st.slider("Gamma", 0.3, 3.0, step=0.05, key=key("gamma"),
                  help="Above 1 brightens, below 1 darkens. Multiplies the automatic value.")
        if kind == "video":
            st.toggle("Remove flicker", key=key("deflicker"))
    with three:
        st.markdown("**Contrast and sharpness**")
        if st.toggle("Local contrast", key=key("clahe")):
            st.slider("Contrast limit", 0.5, 4.0, step=0.1, key=key("clahe_clip"))
        st.slider("Sharpening", 0.0, 1.5, step=0.05, key=key("sharpen_amount"))


def current_config() -> EnhancerConfig:
    base = PRESETS[FIXES[st.session_state.fix] or st.session_state.diagnosis.preset]
    return base.with_(**{field: st.session_state[f"cfg_{field}"] for field in CONTROLS})


def fingerprint(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


# --------------------------------------------------------------------------
# Photo
# --------------------------------------------------------------------------
def photo_result(source: dict[str, Any], config: EnhancerConfig) -> dict[str, Any]:
    """Enhance at full resolution once per setting; keep only encoded files around."""
    key = fingerprint(source["id"], config.to_dict())
    entry = st.session_state.get("result")
    if entry and entry["key"] == key:
        return entry
    with st.spinner("Enhancing..."), storage.job_slot(lambda: None):
        began = time.perf_counter()
        meta: Photo = st.session_state.photo
        pixels = np.load(source["path"].with_suffix(".npy"))
        out = enhance_photo(Photo(pixels, meta.alpha, meta.icc_profile, meta.shrunk, meta.format), config)
        path = storage.session_dir() / f"result-{uuid.uuid4().hex}{out.suffix}"
        storage.clear_session_files("result-*")
        path.write_bytes(encode_photo(out))
        html = viewer.wipe_html(pixels, out.image)
        logger.info("enhanced photo %dx%d in %.2f s", pixels.shape[1], pixels.shape[0],
                    time.perf_counter() - began)
    st.session_state.result = {"key": key, "path": path, "html": html}
    return st.session_state.result


def page_photo(source: dict[str, Any], left: Any, right: Any) -> dict[str, Any] | None:
    config = current_config()
    with left:
        entry = photo_result(source, config)
        st.iframe(entry["html"], alt="Before and after. Drag to compare.")
        st.caption("Drag across the picture to compare.")
    path: Path = entry["path"]
    right.download_button("Download photo", path.read_bytes, f"{source['stem']}-enhanced{path.suffix}",
                          type="primary", width="stretch", on_click="ignore", icon=":material/download:")
    if not st.session_state.get("details"):
        return None
    pixels = np.load(source["path"].with_suffix(".npy"))
    scale = min(1.0, 1280 / max(pixels.shape[:2]))
    small = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else pixels
    return trace_frame(small, config, None)


# --------------------------------------------------------------------------
# Video
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=32, ttl=1800)
def cached_probe(path: str) -> VideoInfo:
    return probe(path)


# Cache keys hold the session's random path, so one visitor never gets another's frame.
@st.cache_data(show_spinner=False, max_entries=12, ttl=1800)
def cached_frame(path: str, size: tuple[int, int], at: float) -> np.ndarray:
    return grab_frame(path, cached_probe(path), size, at)


def trace_frame(frame: np.ndarray, config: EnhancerConfig, tone: Tone | None) -> dict[str, Any]:
    """Enhance one frame and keep every step. ``tone`` replays the rendered exposure."""
    enhancer = VideoEnhancer(config)
    enhancer.process_frame(frame)  # warm up, so the timings shown are representative
    enhancer.reset()
    res = enhancer.process_frame(frame, tone=tone, trace=True)
    return {"stages": res.stages, "timings": res.timings, "gamma": res.tone.gamma, "gain": res.tone.gain}


def choose_part(info: VideoInfo, source_id: str) -> tuple[float, float]:
    if info.duration <= 2:
        return 0.0, info.duration
    end = round(info.duration, 1)
    longest = min(end, MAX_CLIP_SECONDS)
    begin, stop = st.slider("Part to enhance (seconds)", 0.0, end, (0.0, min(longest, 15.0)), step=0.1,
                            format="%.1f", key=f"part_{source_id}")
    if stop - begin > longest + 1e-6:
        stop = begin + longest
        st.caption(f"Up to {MAX_CLIP_SECONDS:g} seconds at a time, so it ends at {stop:.1f}.")
    return begin, min(max(stop, begin + 0.2), info.duration)


def render_video(source: dict[str, Any], config: EnhancerConfig, start: float, stop: float,
                 height: int, key: str, place: Any) -> None:
    bar = place.progress(0.0, "Starting...")
    folder, tag = storage.session_dir(), uuid.uuid4().hex

    def progress(done: int, total: int, elapsed: float) -> None:
        if done % 4 == 0 or done == total:
            left = elapsed / done * (total - done)
            bar.progress(done / total, f"{done / total:.0%}, about {left:.0f} s left" if done < total
                         else "Finishing...")
    with storage.job_slot(lambda: bar.progress(0.0, "Another file is being processed. Yours is next.")):
        storage.clear_session_files("result-*")
        result = process_video(
            source["path"], folder / f"result-{tag}.mp4", config, start=start, duration=stop - start,
            max_short_side=height, compare="split", compare_path=folder / f"result-{tag}-compare.mp4",
            proxy_path=folder / f"result-{tag}-source.mp4", progress=progress)
    logger.info("enhanced video %dx%d, %d frames in %.1f s", result.width, result.height,
                len(result.records), result.wall_seconds)
    st.session_state.result = {"key": key, "value": result}


def page_video(source: dict[str, Any], left: Any, right: Any) -> tuple[dict[str, Any] | None, VideoResult | None]:
    path, config = str(source["path"]), current_config()
    info = cached_probe(path)
    with right:
        start, stop = choose_part(info, source["id"])
        height = min(info.width, info.height)
        limit = min(height, MAX_VIDEO_HEIGHT)
        if limit > 720:
            quality = st.segmented_control("Quality", ["Fast (720p)", f"Full ({limit}p)"], default="Fast (720p)",
                                           required=True)
            limit = 720 if quality.startswith("Fast") else limit
        actions = st.container()
    size = fit_size(info.width, info.height, limit)
    key = fingerprint(source["id"], config.to_dict(), start, stop, limit)
    entry = st.session_state.get("result")
    result: VideoResult | None = entry["value"] if entry and entry["key"] == key else None

    with actions:
        if result is None:
            if st.button("Enhance video", type="primary", width="stretch", icon=":material/auto_fix_high:"):
                try:
                    render_video(source, config, start, stop, limit, key, st)
                    st.rerun()
                except VideoError as exc:
                    st.error(f"The video could not be enhanced. {exc}")
            if entry:
                st.caption("You changed the settings. Enhance again to update the video.")
        else:
            st.download_button("Download video", result.enhanced.read_bytes, f"{source['stem']}-enhanced.mp4",
                               "video/mp4", type="primary", width="stretch", on_click="ignore",
                               icon=":material/download:")
            if result.compare:
                st.download_button("Download before/after video", result.compare.read_bytes,
                                   f"{source['stem']}-before-after.mp4", "video/mp4", width="stretch",
                                   on_click="ignore")
            if result.audio == "failed":
                st.caption("The sound in this file could not be read, so the result is silent.")

    frame = None
    with left:
        if result is not None:
            show_player(result)
        if result is None or st.session_state.get("details"):
            picture = st.container()
            position = st.slider("Moment to inspect" if result else "Preview another moment", 0.0, 1.0, step=0.01,
                                 key="position", format="percent")
            index = round(position * max(stop - start - 1 / info.fps, 0) * info.fps)
            tone = result.tone(index) if result and index < len(result.records) else None
            pixels = cached_frame(path, size, round(start + index / info.fps, 4))
            frame = trace_frame(pixels, config, tone)
            if result is None:
                with picture:
                    st.iframe(viewer.wipe_html(pixels, frame["stages"]["Final mix"]),
                              alt="Before and after of one frame. Drag to compare.")
                    st.caption("This is a preview of one moment. Drag across the picture to compare.")
    return frame, result


def show_player(result: VideoResult) -> None:
    if result.source_proxy is None:
        st.video(str(result.enhanced))
        return
    size = result.enhanced.stat().st_size + result.source_proxy.stat().st_size
    if size <= SYNC_PLAYER_LIMIT:
        st.iframe(viewer.player_html(result.source_proxy, result.enhanced, result.width, result.height,
                                     result.fps, result.audio == "kept"),
                  alt="Before and after video on one player")
        return
    one, two = st.columns(2)
    one.markdown("**Before**")
    one.video(str(result.source_proxy))
    two.markdown("**After**")
    two.video(str(result.enhanced))


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
def page_editor(source: dict[str, Any]) -> None:
    left, right = st.columns([3, 1], gap="large")
    with right:
        st.subheader("Photo" if source["kind"] == "photo" else "Video")
        if st.session_state.notice:
            st.caption(st.session_state.notice)
        basic_settings()
    below = st.container()
    with below.expander("Advanced settings"):
        advanced_settings(source["kind"])
        if current_config() != PRESETS[FIXES[st.session_state.fix] or st.session_state.diagnosis.preset]:
            st.button("Reset to the recommended settings", on_click=on_fix_change)

    result = None
    if source["kind"] == "photo":
        frame = page_photo(source, left, right)
    else:
        frame, result = page_video(source, left, right)
    right.button("Use another file", on_click=close_file, width="stretch", icon=":material/arrow_back:")

    with below:
        st.toggle("Show what each step did", key="details")
        if st.session_state.details and frame:
            views = ["Steps", "Scopes", *(["Timeline"] if result else [])]
            view = st.segmented_control("View", views, default="Steps", required=True, label_visibility="collapsed")
            if view == "Steps":
                details.steps(frame, current_config())
            elif view == "Scopes":
                details.scopes(frame)
            elif result:
                details.timeline(result)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    st.set_page_config(page_title="Enhancement Lab: fix photos and videos", page_icon=":material/auto_fix_high:",
                       layout="wide", menu_items={"About": "Classical image processing. No AI model, no tracking."})
    st.html(STYLE)
    storage.start_cleaner()
    storage.session_dir()
    source = st.session_state.get("source")
    if source and not source["path"].exists():
        close_file()
        st.info("Your file was deleted after a long break. Add it again to continue.")
        source = None
    if not source:
        page_start()
        return
    # Streamlit drops the state of widgets that are not on screen; re-assigning keeps it.
    st.session_state.setdefault("position", 0.4)
    for name in ("position", *(f"cfg_{field}" for field in CONTROLS)):
        st.session_state[name] = st.session_state[name]
    try:
        page_editor(source)
    except (VideoError, ImageError) as exc:
        st.error(f"Something went wrong with this file. {exc}")


main()
