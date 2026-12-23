#!/usr/bin/env python3
"""Enhance a photo or a video from the command line.

    python scripts/enhance_cli.py photo.jpg -o better.jpg
    python scripts/enhance_cli.py input.mp4 -o enhanced.mp4
    python scripts/enhance_cli.py input.mp4 -o out.mp4 --preset low_light --max-height 720
    python scripts/enhance_cli.py input.mp4 -o out.mp4 --start 5 --duration 10 \\
        --compare split --metrics out.csv
    python scripts/enhance_cli.py --demo "Faulty sensor" -o demo.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from video_enhancer import (
    PRESETS,
    EnhancerConfig,
    ImageError,
    VideoError,
    diagnose,
    encode_photo,
    enhance_photo,
    process_video,
    read_photo,
)
from video_enhancer.config import DENOISE_METHODS, DENOISE_SCOPES
from video_enhancer.image_io import IMAGE_SUFFIXES
from video_enhancer.synthetic import DEMO_PRESETS, DEMOS, write_demo
from video_enhancer.video_io import COMPARE_LAYOUTS, sample_frames


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Classical video enhancement in the LAB luminance channel.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("input", nargs="?", type=Path, help="photo or video to enhance")
    src.add_argument("--demo", choices=list(DEMOS), help="use a generated demo clip instead of a file")
    p.add_argument("-o", "--output", type=Path, required=True,
                   help="output file: .mp4 for video, .jpg/.png/.webp for photos")
    p.add_argument("-f", "--force", action="store_true", help="overwrite existing outputs")

    clip = p.add_argument_group("clip")
    clip.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    clip.add_argument("--duration", type=float, help="seconds to process (default: to the end)")
    clip.add_argument("--max-height", type=int, metavar="PX",
                      help="limit the short side, e.g. 720 for a fast export")
    clip.add_argument("--no-audio", action="store_true", help="drop the original audio")
    clip.add_argument("--crf", type=int, default=18, help="H.264 quality, lower is better")

    out = p.add_argument_group("extra outputs")
    out.add_argument("--compare", choices=COMPARE_LAYOUTS, default="none",
                     help="also write OUTPUT_compare.mp4")
    out.add_argument("--metrics", type=Path, help="write per-frame metrics to a .csv or .json file")

    # Defaults are None so that only flags the user typed override the preset.
    cfg = p.add_argument_group("settings (override the preset)")
    cfg.add_argument("--preset", choices=["auto", *PRESETS], default="auto",
                     help="starting point; auto measures the input and chooses")
    cfg.add_argument("--config", type=Path, help="JSON file of settings; replaces the preset")
    cfg.add_argument("--denoise", choices=DENOISE_METHODS, default=argparse.SUPPRESS)
    cfg.add_argument("--denoise-scope", choices=DENOISE_SCOPES, default=argparse.SUPPRESS)
    cfg.add_argument("--amf-max-window", type=int, choices=(3, 5, 7, 9, 11), default=argparse.SUPPRESS)
    cfg.add_argument("--amf-compressed", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                     help="extra AMF pass for specks smeared by video compression")
    cfg.add_argument("--gamma", type=float, default=argparse.SUPPRESS,
                     help="above 1 brightens, below 1 darkens; multiplies auto gamma")
    cfg.add_argument("--auto-gamma", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
    cfg.add_argument("--deflicker", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
    cfg.add_argument("--clahe", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
    cfg.add_argument("--clahe-clip", type=float, default=argparse.SUPPRESS)
    cfg.add_argument("--sharpen-amount", type=float, default=argparse.SUPPRESS, help="0 disables sharpening")
    cfg.add_argument("--strength", type=float, default=argparse.SUPPRESS,
                     help="0 = denoised only, 1 = fully enhanced")
    return p


OVERRIDES = ("denoise", "denoise_scope", "amf_max_window", "amf_compressed", "gamma", "auto_gamma", "deflicker",
             "clahe", "clahe_clip", "sharpen_amount", "strength")


def resolve_config(args: argparse.Namespace, samples: Callable[[], list[np.ndarray]]) -> EnhancerConfig:
    if args.config:
        base = EnhancerConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    elif args.preset != "auto":
        base = PRESETS[args.preset]
    elif args.demo:
        base = PRESETS[DEMO_PRESETS[args.demo]]
    else:
        found = diagnose(samples())
        print(f"{found.summary} [preset: {found.preset}]", file=sys.stderr)
        base = PRESETS[found.preset]
    return base.with_(**{k: getattr(args, k) for k in OVERRIDES if hasattr(args, k)})


def run_photo(args: argparse.Namespace) -> None:
    photo = read_photo(args.input)
    photo.format = {".png": "PNG", ".webp": "WEBP"}.get(args.output.suffix.lower(), "JPEG")
    result = enhance_photo(photo, resolve_config(args, lambda: [photo.image]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encode_photo(result))
    print(f"Wrote {args.output}  {result.image.shape[1]}x{result.image.shape[0]}")


def show_progress(done: int, total: int, elapsed: float) -> None:
    if done % 5 and done != total:
        return
    rate = done / max(elapsed, 1e-9)
    print(f"\r  {done}/{total} frames  {rate:5.1f} fps  {(total - done) / max(rate, 1e-9):4.0f} s left ",
          end="", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    compare_path = (args.output.with_name(f"{args.output.stem}_compare.mp4")
                    if args.compare != "none" else None)
    is_photo = bool(args.input and args.input.suffix.lower() in IMAGE_SUFFIXES)
    allowed = (".jpg", ".jpeg", ".png", ".webp") if is_photo else (".mp4",)
    if args.output.suffix.lower() not in allowed:
        parser.error(f"--output must end in {' or '.join(allowed)}")
    if args.input and args.output.resolve() == args.input.resolve():
        parser.error("--output would overwrite the input")
    if args.metrics and args.metrics.suffix.lower() not in (".csv", ".json"):
        parser.error("--metrics must end in .csv or .json")
    for path in (args.output, compare_path, args.metrics):
        if path and path.exists() and not args.force:
            parser.error(f"{path} already exists; pass --force to overwrite it")

    try:
        if is_photo:
            run_photo(args)
            return 0
        with tempfile.TemporaryDirectory() as tmp:
            source = args.input or write_demo(args.demo, Path(tmp) / "demo.mp4")
            config = resolve_config(args, lambda: sample_frames(source))
            result = process_video(
                source, args.output, config, start=args.start, duration=args.duration,
                max_short_side=args.max_height, compare=args.compare, compare_path=compare_path,
                keep_audio=not args.no_audio, crf=args.crf, progress=show_progress)
    except (VideoError, ImageError, ValueError, TypeError, OSError) as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped; no output was written.", file=sys.stderr)
        return 130

    if args.metrics:
        if args.metrics.suffix.lower() == ".csv":
            result.write_csv(args.metrics)
        else:
            args.metrics.write_text(result.to_json(), encoding="utf-8")
    s = result.summary()
    print(f"\nWrote {result.enhanced}  {s['width']}x{s['height']}, {s['frames']} frames at "
          f"{s['fps']:g} fps, audio: {s['audio']}")
    if result.compare:
        print(f"Wrote {result.compare}")
    if args.metrics:
        print(f"Wrote {args.metrics}")
    print(f"Enhancement {s['enhance_ms_per_frame']:.1f} ms/frame; {s['render_fps']:.1f} fps including "
          f"decode, encode and metrics")
    print(f"Flicker {s['flicker_source']:.2f}% -> {s['flicker_enhanced']:.2f}%; "
          f"similarity to source (amount of change, not quality): SSIM {s['mean_ssim_to_source']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
