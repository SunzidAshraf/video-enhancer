"""Video decoding, encoding and audio remuxing through FFmpeg pipes.

Decoding through FFmpeg rather than ``cv2.VideoCapture`` gives constant frame
rate (phone clips are usually variable), correct rotation, exact trimming and a
known colour matrix, all of which are needed for audio to stay in sync and for
colours to survive the round trip.
"""
from __future__ import annotations

import contextlib
import csv
import json
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Generator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import EnhancerConfig
from .metrics import flicker_index, mean_luma, psnr, ssim
from .pipeline import STAGES, VideoEnhancer
from .temporal import Tone

COMPARE_LAYOUTS = ("none", "split", "side")
MAX_FPS = 60.0


class VideoError(RuntimeError):
    """A video could not be read or written; the message is safe to show to users."""


def ffmpeg_path() -> str:
    """System FFmpeg if installed, otherwise the binary bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise VideoError("FFmpeg was not found. Install it, or pip install imageio-ffmpeg.") from exc


# --------------------------------------------------------------------------
# Probing
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool
    color_tag: str | None = None

    @property
    def frames(self) -> int:
        return max(1, round(self.duration * self.fps))


#: Only real container formats may be opened. FFmpeg detects formats by content,
#: so without this a text playlist renamed to .mp4 could make it read other files.
SAFE_INPUT = ["-protocol_whitelist", "file,pipe,fd",
              "-format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi",
              "-max_pixels", str(8192 * 4352)]
_RATES = {23.98: 24000 / 1001, 29.97: 30000 / 1001, 59.94: 60000 / 1001}


def _run(args: list[str], timeout: float = 60.0) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run([ffmpeg_path(), "-hide_banner", "-nostdin", *args],
                              capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise VideoError("This video took too long to read.") from exc


def probe(path: str | Path) -> VideoInfo:
    """Read dimensions, rate, duration and audio presence. Needs no ffprobe."""
    path = str(path)
    if not Path(path).is_file():
        raise VideoError(f"File not found: {path}")
    # A decoded frame is the only size that reliably accounts for rotation.
    still = _run(["-v", "error", *SAFE_INPUT, "-i", path, "-map", "0:v:0", "-frames:v", "1",
                  "-c:v", "ppm", "-f", "image2pipe", "pipe:1"]).stdout
    first = cv2.imdecode(np.frombuffer(still, np.uint8), cv2.IMREAD_COLOR) if still else None
    if first is None:
        raise VideoError("This file could not be decoded as video. Try MP4 (H.264).")

    text = _run([*SAFE_INPUT, "-i", path]).stderr.decode(errors="replace")
    video_line = next((ln for ln in text.splitlines() if "Video:" in ln), "")
    rate = re.search(r"([\d.]+) fps", video_line) or re.search(r"([\d.]+) tbr", video_line)
    fps = float(rate.group(1)) if rate else 30.0
    fps = min(_RATES.get(fps, fps), MAX_FPS) if fps > 0 else 30.0

    duration = _clock(re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", text))
    if duration <= 0:  # browser recordings often carry no duration, so count packets
        log = _run([*SAFE_INPUT, "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "null", "-"])
        times = re.findall(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", log.stderr.decode(errors="replace"))
        duration = max((int(h) * 3600 + int(m) * 60 + float(s) for h, m, s in times), default=0.0)
    if duration <= 0:
        raise VideoError("The video's duration could not be determined.")
    tag = re.search(r"\b(bt709|bt2020\w*|smpte170m|bt470bg)\b", video_line)
    return VideoInfo(first.shape[1], first.shape[0], fps, duration,
                     bool(re.search(r"Stream #.*Audio:", text)), tag.group(1) if tag else None)


def _clock(match: re.Match[str] | None) -> float:
    if match is None:
        return 0.0
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def fit_size(width: int, height: int, max_short_side: int | None) -> tuple[int, int]:
    """Shrink (never enlarge) to a short-side limit and round to even dimensions.

    H.264 with 4:2:0 chroma needs even sizes. 1080 rows stay 1080; the original
    imageio writer silently stretched them to 1088.
    """
    scale = min(1.0, max_short_side / min(width, height)) if max_short_side else 1.0

    def even(value: int) -> int:
        return max(2, round(value * scale / 2) * 2 if scale < 1 else value // 2 * 2)
    return even(width), even(height)


# --------------------------------------------------------------------------
# Pipes
# --------------------------------------------------------------------------
def read_frames(path: str | Path, info: VideoInfo, size: tuple[int, int],
                start: float = 0.0, duration: float | None = None) -> Generator[np.ndarray, None, None]:
    """Yield BGR frames at a constant ``info.fps``."""
    w, h = size
    # Untagged files follow the usual convention: BT.709 for HD, BT.601 below.
    matrix = info.color_tag or ("bt709" if min(info.width, info.height) >= 720 else "smpte170m")
    matrix = "bt2020" if matrix.startswith("bt2020") else matrix
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", *SAFE_INPUT, "-ss", f"{start:.3f}", "-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-map", "0:v:0", "-an", "-vf",
            f"fps={info.fps:.6f},scale={w}:{h}:flags=area+accurate_rnd+full_chroma_int"
            f":in_color_matrix={matrix}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    size_bytes = w * h * 3
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=size_bytes)
        assert proc.stdout is not None  # noqa: S101 - guaranteed by stdout=PIPE
        count = 0
        try:
            while True:
                data = proc.stdout.read(size_bytes)
                if len(data) < size_bytes:
                    break
                count += 1
                yield np.frombuffer(data, np.uint8).reshape(h, w, 3)
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
        if count == 0:
            err.seek(0)
            detail = err.read().decode(errors="replace").strip().splitlines()
            raise VideoError("No frames could be decoded" + (f": {detail[-1]}" if detail else "."))


def grab_frame(path: str | Path, info: VideoInfo, size: tuple[int, int], at: float) -> np.ndarray:
    """Decode the single frame shown at ``at`` seconds."""
    at = min(max(at, 0.0), max(0.0, info.duration - 1.5 / info.fps))
    frames = read_frames(path, info, size, start=at, duration=2.5 / info.fps)
    try:
        return next(frames).copy()
    finally:
        frames.close()


def sample_frames(path: str | Path, start: float = 0.0, duration: float | None = None,
                  count: int = 3) -> list[np.ndarray]:
    """A few evenly spaced full-resolution frames, for analysis."""
    info = probe(path)
    span = min(duration or info.duration, info.duration - start)
    size = fit_size(info.width, info.height, None)
    return [grab_frame(path, info, size, start + span * (i + 0.5) / count) for i in range(count)]


def measure_flicker(path: str | Path, start: float = 0.0, duration: float = 2.0) -> float:
    """Flicker index of the first seconds of a clip, judged on tiny frames."""
    levels = [mean_luma(f) for f in read_frames(path, probe(path), (64, 36), start, duration)]
    return flicker_index(levels)


class H264Writer:
    """Pipe BGR frames into a browser-safe, BT.709-tagged H.264 MP4."""

    def __init__(self, path: str | Path, size: tuple[int, int], fps: float,
                 crf: int = 18, preset: str = "veryfast") -> None:
        self.size = size
        w, h = size
        self._err = tempfile.TemporaryFile()  # noqa: SIM115 - closed in close() and abort()
        self._proc = subprocess.Popen(
            [ffmpeg_path(), "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "pipe:0", "-an",
             "-vf", "scale=flags=bicubic+accurate_rnd:out_color_matrix=bt709:out_range=tv",
             "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
             "-color_range", "tv", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stderr=self._err)

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            raise ValueError(f"frame is {frame.shape[1]}x{frame.shape[0]}, writer expects {self.size}")
        assert self._proc.stdin is not None  # noqa: S101 - guaranteed by stdin=PIPE
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).data)
        except BrokenPipeError:
            self._proc.wait()
            raise VideoError(f"FFmpeg stopped while encoding: {self._message()}") from None

    def _message(self) -> str:
        self._err.seek(0)
        return self._err.read().decode(errors="replace").strip()[-400:] or "unknown error"

    def close(self) -> None:
        if self._proc.stdin and not self._proc.stdin.closed:
            with contextlib.suppress(BrokenPipeError):
                self._proc.stdin.close()
        code, message = self._proc.wait(), ""
        if code:
            message = self._message()
        self._err.close()
        if code:
            raise VideoError(f"Encoding failed: {message}")

    def abort(self) -> None:
        self._proc.kill()
        self._proc.wait()
        self._err.close()


def remux_audio(video: Path, source: Path, output: Path, start: float, duration: float) -> bool:
    """Copy ``video`` untouched and add the matching slice of ``source``'s audio.

    Returns False, leaving a silent video at ``output``, if the audio cannot be used.
    """
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-y", "-i", str(video),
           *SAFE_INPUT,
           "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(source),
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
           "-t", f"{duration:.3f}", "-movflags", "+faststart", str(output)]
    if subprocess.run(cmd, capture_output=True).returncode == 0:
        return True
    shutil.copyfile(video, output)
    return False


# --------------------------------------------------------------------------
# Comparison layouts
# --------------------------------------------------------------------------
def _label(image: np.ndarray, text: str, right: bool) -> None:
    h, w = image.shape[:2]
    scale = max(0.45, min(h, w) / 900)
    thick = max(1, round(scale * 1.6))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = round(10 * scale) + 4
    x = w - tw - 3 * pad if right else pad
    cv2.rectangle(image, (x, pad), (x + tw + 2 * pad, pad * 2 + th + base), (28, 28, 28), -1)
    cv2.putText(image, text, (x + pad, pad + th + base // 2 + pad // 2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (236, 236, 236), thick, cv2.LINE_AA)


def compose_compare(source: np.ndarray, enhanced: np.ndarray, layout: str) -> np.ndarray:
    """``split`` shows one scene divided down the middle; ``side`` shows both in full."""
    if layout == "side":
        out = np.hstack([source, enhanced])
    elif layout == "split":
        out = enhanced.copy()
        mid, half = source.shape[1] // 2, max(1, source.shape[1] // 960)
        out[:, :mid] = source[:, :mid]
        out[:, mid - half:mid + half] = 236
    else:
        raise ValueError(f"layout must be 'split' or 'side', not {layout!r}")
    _label(out, "Before", right=False)
    _label(out, "After", right=True)
    return out


# --------------------------------------------------------------------------
# Whole-clip processing
# --------------------------------------------------------------------------
@dataclass
class FrameRecord:
    """One row of the exported metrics."""

    frame: int
    time_s: float
    luma_source: float
    luma_enhanced: float
    gamma: float
    gain: float
    scene_cut: bool
    #: Similarity to the *source*: a measure of change, not of quality.
    ssim_to_source: float | None
    psnr_to_source: float | None
    stage_ms: dict[str, float]


@dataclass
class VideoResult:
    enhanced: Path
    compare: Path | None
    source_proxy: Path | None
    width: int
    height: int
    fps: float
    start: float
    audio: str  # "kept", "none" (source is silent), "off" or "failed"
    wall_seconds: float
    config: EnhancerConfig
    records: list[FrameRecord] = field(default_factory=list)

    def tone(self, index: int) -> Tone:
        r = self.records[index]
        return Tone(r.gamma, r.gain, r.scene_cut)

    def stage_means(self) -> dict[str, float]:
        return {s: float(np.mean([r.stage_ms[s] for r in self.records])) for s in STAGES}

    def summary(self) -> dict:
        ssims = [r.ssim_to_source for r in self.records if r.ssim_to_source is not None]
        psnrs = [r.psnr_to_source for r in self.records
                 if r.psnr_to_source is not None and np.isfinite(r.psnr_to_source)]
        enhance_ms = sum(self.stage_means().values())
        return {
            "frames": len(self.records), "width": self.width, "height": self.height,
            "fps": round(self.fps, 3), "start_s": self.start, "audio": self.audio,
            "wall_seconds": round(self.wall_seconds, 2),
            "render_fps": round(len(self.records) / max(self.wall_seconds, 1e-9), 2),
            "enhance_ms_per_frame": round(enhance_ms, 2),
            "stage_ms": {k: round(v, 3) for k, v in self.stage_means().items()},
            "mean_ssim_to_source": round(float(np.mean(ssims)), 4) if ssims else None,
            "mean_psnr_to_source": round(float(np.mean(psnrs)), 2) if psnrs else None,
            "flicker_source": round(flicker_index([r.luma_source for r in self.records]), 3),
            "flicker_enhanced": round(flicker_index([r.luma_enhanced for r in self.records]), 3),
            "scene_cuts": sum(r.scene_cut for r in self.records),
        }

    def rows(self) -> list[dict]:
        out = []
        for r in self.records:
            row = asdict(r)
            row.update({f"ms_{k}": round(v, 3) for k, v in row.pop("stage_ms").items()})
            out.append(row)
        return out

    def write_csv(self, path: str | Path) -> None:
        rows = self.rows()
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def to_json(self) -> str:
        def finite(v: object) -> object:
            return None if isinstance(v, float) and not np.isfinite(v) else v
        frames = [{k: finite(v) for k, v in row.items()} for row in self.rows()]
        return json.dumps({"summary": self.summary(), "config": self.config.to_dict(),
                           "frames": frames}, indent=2)


def process_video(source: str | Path, output: str | Path, config: EnhancerConfig | None = None, *,
                  start: float = 0.0, duration: float | None = None,
                  max_short_side: int | None = None, compare: str = "none",
                  compare_path: str | Path | None = None, proxy_path: str | Path | None = None,
                  keep_audio: bool = True, metrics_every: int = 5, crf: int = 18,
                  progress: Callable[[int, int, float], None] | None = None) -> VideoResult:
    """Enhance a clip and write an H.264 MP4 (plus optional comparison and proxy).

    ``metrics_every`` controls how often the similarity metrics run; at full
    rate they can cost as much as the enhancement itself. ``progress`` receives
    ``(done, total, elapsed_seconds)``. The output appears only once complete.
    """
    if compare not in COMPARE_LAYOUTS:
        raise ValueError(f"compare must be one of {COMPARE_LAYOUTS}")
    if compare != "none" and compare_path is None:
        raise ValueError("compare_path is required when compare is enabled")
    source, output, config = Path(source), Path(output), config or EnhancerConfig()
    info = probe(source)
    if output.resolve() == source.resolve():
        raise ValueError("output would overwrite the source video")
    if not 0 <= start < info.duration:
        raise ValueError(f"start must be between 0 and {info.duration:.2f} s")
    duration = min(duration or info.duration, info.duration - start)
    if duration <= 0:
        raise ValueError("duration must be > 0")
    size = fit_size(info.width, info.height, max_short_side)
    total = max(1, round(duration * info.fps))
    output.parent.mkdir(parents=True, exist_ok=True)

    enhancer, records = VideoEnhancer(config), []
    writers: list[H264Writer] = []
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".render-") as tmp:
        silent = Path(tmp) / "silent.mp4"
        compare_tmp, proxy_tmp = Path(tmp) / "compare.mp4", Path(tmp) / "proxy.mp4"
        clock = time.perf_counter()
        try:
            main = H264Writer(silent, size, info.fps, crf)
            writers.append(main)
            side = proxy = None
            if compare != "none":
                wide = (size[0] * 2, size[1]) if compare == "side" else size
                side = H264Writer(compare_tmp, wide, info.fps, crf)
                writers.append(side)
            if proxy_path:
                proxy = H264Writer(proxy_tmp, size, info.fps, crf=23, preset="ultrafast")
                writers.append(proxy)

            for i, frame in enumerate(read_frames(source, info, size, start, duration)):
                res = enhancer.process_frame(frame)
                main.write(res.image)
                if side:
                    side.write(compose_compare(frame, res.image, compare))
                if proxy:
                    proxy.write(frame)
                sample = metrics_every > 0 and i % metrics_every == 0
                records.append(FrameRecord(
                    i, round(start + i / info.fps, 4), round(mean_luma(frame), 3),
                    round(mean_luma(res.image), 3), round(res.tone.gamma, 4),
                    round(res.tone.gain, 4), res.tone.scene_cut,
                    round(ssim(frame, res.image, max_side=960), 4) if sample else None,
                    round(psnr(frame, res.image), 3) if sample else None, res.timings))
                if progress:
                    progress(min(i + 1, total), total, time.perf_counter() - clock)
            for writer in writers:
                writer.close()
        except BaseException:
            for writer in writers:
                if writer._proc.poll() is None:
                    writer.abort()
            raise

        final, length = Path(tmp) / "final.mp4", len(records) / info.fps
        audio = "off" if not keep_audio else "none"
        if keep_audio and info.has_audio:
            audio = "kept" if remux_audio(silent, source, final, start, length) else "failed"
        else:
            silent.replace(final)
        final.replace(output)
        if side and compare_path:
            compare_final = Path(tmp) / "compare_final.mp4"
            if audio == "kept":
                remux_audio(compare_tmp, source, compare_final, start, length)
            else:
                compare_tmp.replace(compare_final)
            compare_final.replace(Path(compare_path))
        if proxy and proxy_path:
            proxy_tmp.replace(Path(proxy_path))

    return VideoResult(output, Path(compare_path) if side and compare_path else None,
                       Path(proxy_path) if proxy and proxy_path else None, *size, info.fps, start, audio,
                       time.perf_counter() - clock, config, records)
