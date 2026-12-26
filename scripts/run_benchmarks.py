#!/usr/bin/env python3
"""Reproduce every number in docs/DETAILS.md.

    python scripts/run_benchmarks.py            # full run, updates docs/
    python scripts/run_benchmarks.py --quick    # smoke test, prints only

Recovery is measured against a *clean reference*: clean clips are damaged in a
known way, enhanced, and compared with the undamaged original. References are
four photographs bundled with scikit-image, panned to make short clips, plus
the procedural harbour scene.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import scipy
import scipy.fft as sfft

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from legacy_baselines import legacy_app, legacy_mask, legacy_script

from video_enhancer import PRESETS, STAGES, EnhancerConfig, VideoEnhancer
from video_enhancer.filters import WORKERS, denoise, sharpen_fft, sharpen_spatial
from video_enhancer.metrics import flicker_index, mean_luma, psnr, ssim
from video_enhancer.synthetic import DEMO_PRESETS, DEMOS, Degradation, HarbourScene
from video_enhancer.video_io import H264Writer, probe, read_frames

H264 = ", then H.264"  # rows with this suffix are encoded and decoded before enhancement
DAMAGE: dict[str, tuple[Degradation, str]] = {
    "Salt and pepper, 5%": (Degradation("", salt_pepper=0.05), "impulse_noise"),
    "Salt and pepper, 5%" + H264: (Degradation("", salt_pepper=0.05), "impulse_noise"),
    "Gaussian noise, sigma 10": (Degradation("", gaussian_sigma=10), "grainy"),
    "Underexposed + noise": (Degradation("", gamma=0.45, gaussian_sigma=3), "low_light"),
    "Low contrast": (Degradation("", contrast=0.5), "balanced"),
    "Soft focus, sigma 1.2": (Degradation("", blur_sigma=1.2), "balanced"),
    "Flicker, 7%": (Degradation("", flicker=0.07), "balanced"),
}


def clean_clips(frames: int) -> dict[str, list[np.ndarray]]:
    from skimage import data
    clips = {}
    for name in ("astronaut", "coffee", "chelsea", "rocket"):
        photo = cv2.cvtColor(getattr(data, name)(), cv2.COLOR_RGB2BGR)
        h, w = photo.shape[0] // 2 * 2, int(photo.shape[1] * 0.85) // 2 * 2
        steps = np.linspace(0, photo.shape[1] - w, frames).astype(int)
        clips[name] = [photo[:h, x:x + w].copy() for x in steps]
    scene = HarbourScene(640, 360)
    clips["harbour"] = [scene.frame(i / 24) for i in range(frames)]
    return clips


def through_h264(frames: list[np.ndarray], crf: int = 18) -> list[np.ndarray]:
    """What a real file does to the damage: 4:2:0 chroma and lossy compression."""
    size = (frames[0].shape[1], frames[0].shape[0])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "clip.mp4"
        writer = H264Writer(path, size, 24, crf=crf)
        for frame in frames:
            writer.write(frame)
        writer.close()
        decoded = [f.copy() for f in read_frames(path, probe(path), size)]
    if len(decoded) != len(frames):
        raise RuntimeError("H.264 round trip changed the frame count")
    return decoded


def ablation_steps(cfg: EnhancerConfig) -> dict[str, EnhancerConfig]:
    """Switch stages on one at a time, in pipeline order."""
    denoised = cfg.with_(auto_gamma=False, deflicker=False, clahe=False, sharpen_amount=0.0)
    exposed = denoised.with_(auto_gamma=cfg.auto_gamma, deflicker=cfg.deflicker)
    contrasted = exposed.with_(clahe=cfg.clahe)
    return {"+ denoise": denoised, "+ exposure": exposed, "+ contrast": contrasted,
            "+ sharpen (full)": contrasted.with_(sharpen_amount=cfg.sharpen_amount)}


def recovery(frames: int) -> dict:
    clips, table = clean_clips(frames), {}
    for label, (damage, preset) in DAMAGE.items():
        scores: dict[str, list] = {}
        for name, clip in clips.items():
            rng = np.random.default_rng(sum(map(ord, name)))
            damaged = [damage.apply(f, rng) for f in clip]
            if label.endswith(H264):
                damaged = through_h264(damaged)
            outputs = {"Damaged input": damaged,
                       "Original app.py": [legacy_app(f) for f in damaged],
                       "Original project.py": [legacy_script(f) for f in damaged]}
            for step, cfg in ablation_steps(PRESETS[preset]).items():
                enhancer = VideoEnhancer(cfg)
                outputs[step] = [enhancer.process_frame(f).image for f in damaged]
            for variant, result in outputs.items():
                scores.setdefault(variant, []).append((
                    np.mean([min(psnr(c, r), 60.0) for c, r in zip(clip, result, strict=True)]),
                    np.mean([ssim(c, r) for c, r in zip(clip, result, strict=True)]),
                    flicker_index([mean_luma(r) for r in result])))
        table[label] = {"preset": preset, "scores": {
            v: dict(zip(("psnr", "ssim", "flicker"), map(float, np.mean(s, axis=0)), strict=True))
            for v, s in scores.items()}}
        print(f"  {label}", flush=True)
    return table


def timed(fn, repeats: int) -> float:
    """Median milliseconds, after one warm-up call."""
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples) * 1000)


def test_frame(size: tuple[int, int]) -> np.ndarray:
    frame = cv2.resize(HarbourScene().frame(2.0), size, interpolation=cv2.INTER_CUBIC)
    return Degradation("", gaussian_sigma=4).apply(frame, np.random.default_rng(0))


SIZES = {"480p": (854, 480), "720p": (1280, 720), "1080p": (1920, 1080), "2160p": (3840, 2160)}


def fft_speed(sizes: dict, repeats: int) -> dict:
    table = {}
    for name, (w, h) in sizes.items():
        luma = cv2.cvtColor(test_frame((w, h)), cv2.COLOR_BGR2LAB)[..., 0]
        x, mask = luma.astype(np.float32), legacy_mask(h, w, 1.0)
        half = mask[:, : w // 2 + 1]
        table[name] = {
            "fft2": timed(lambda: np.real(np.fft.ifft2(np.fft.fft2(x) * mask)), repeats),
            "rfft2_1": timed(lambda: sfft.irfft2(sfft.rfft2(x) * half, s=(h, w)), repeats),
            "full_stage": timed(lambda: sharpen_fft(luma), repeats),
            "spatial": timed(lambda: sharpen_spatial(luma), repeats)}
        print(f"  {name}", flush=True)
    return table


def denoisers(repeats: int) -> dict:
    scene, rng = [f[0] for f in clean_clips(1).values()], np.random.default_rng(0)
    frame, table = test_frame(SIZES["720p"]), {}
    options = {"AMF, colour": dict(denoise="amf"),
               "AMF, colour, smeared specks": dict(denoise="amf", amf_compressed=True),
               "AMF, L only": dict(denoise="amf", denoise_scope="luma"),
               "AMF textbook, colour": dict(denoise="amf", amf_threshold=0),
               "Median 3x3": dict(denoise="median"), "Bilateral": dict(denoise="bilateral"),
               "Non-local means": dict(denoise="nlm")}
    tests = {"impulse": Degradation("", salt_pepper=0.05), "gaussian": Degradation("", gaussian_sigma=10),
             "clean": Degradation("")}
    damaged = {k: [d.apply(c, rng) for c in scene] for k, d in tests.items()}
    damaged["impulse_h264"] = [through_h264([x] * 3)[1] for x in damaged["impulse"]]

    def run(cfg: EnhancerConfig, image: np.ndarray) -> np.ndarray:
        if cfg.denoise_scope == "color":
            return denoise(image, cfg)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        cv2.insertChannel(denoise(cv2.extractChannel(lab, 0), cfg), lab, 0)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    table["No filter"] = {k: float(np.mean([min(psnr(c, x), 60) for c, x in zip(scene, xs, strict=True)]))
                          for k, xs in damaged.items()} | {"ms": 0.0}
    for name, overrides in options.items():
        cfg = EnhancerConfig(**overrides)
        table[name] = {k: float(np.mean([min(psnr(c, run(cfg, x)), 60) for c, x in zip(scene, xs, strict=True)]))
                       for k, xs in damaged.items()}
        table[name]["ms"] = timed(lambda: run(cfg, frame), 2 if cfg.denoise == "nlm" else repeats)
        print(f"  {name}", flush=True)
    return table


def throughput(sizes: dict, repeats: int) -> dict:
    table = {}
    for name, size in sizes.items():
        frame, table[name] = test_frame(size), {}
        mask = legacy_mask(size[1], size[0], 1.0)
        table[name]["original app.py"] = {"total": timed(lambda: legacy_app(frame, mask), repeats)}
        for preset in ("balanced", "low_light", "grainy", "impulse_noise"):
            enhancer = VideoEnhancer(PRESETS[preset])
            enhancer.process_frame(frame)
            runs = [enhancer.process_frame(frame).timings for _ in range(repeats)]
            stages = {s: float(np.median([r[s] for r in runs])) for s in STAGES}
            table[name][preset] = {"total": sum(stages.values()), "stages": stages}
        print(f"  {name}", flush=True)
    return table


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def md_table(header: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, align, *rows])


def render(results: dict) -> dict[str, str]:
    blocks, rec = {}, results["recovery"]
    variants = list(next(iter(rec.values()))["scores"])

    def grid(metric: str, fmt: str) -> str:
        rows = []
        for label, entry in rec.items():
            values = [entry["scores"][v][metric] for v in variants]
            best = max(values)
            rows.append([label] + [f"**{v:{fmt}}**" if f"{v:{fmt}}" == f"{best:{fmt}}" else f"{v:{fmt}}"
                                   for v in values])
        return md_table(["Damage", *variants], rows)
    blocks["recovery-psnr"], blocks["recovery-ssim"] = grid("psnr", ".1f"), grid("ssim", ".3f")
    flick = rec["Flicker, 7%"]["scores"]
    blocks["flicker"] = md_table(
        ["", *variants], [["Flicker (lower is steadier)"] + [f"{flick[v]['flicker']:.2f}%" for v in variants]])
    blocks["fft"] = md_table(
        ["Frame", "Original `fft2`", "`rfft2`, 1 thread", "New stage (`rfft2`, padded, threaded)",
         "Speedup vs original", "Spatial Gaussian"],
        [[k, f"{v['fft2']:.1f} ms", f"{v['rfft2_1']:.1f} ms", f"{v['full_stage']:.1f} ms",
          f"**{v['fft2'] / v['full_stage']:.1f}x**", f"{v['spatial']:.1f} ms"]
         for k, v in results["fft"].items()])
    blocks["denoisers"] = md_table(
        ["Filter", "Salt and pepper 5%", "Same, after H.264", "Gaussian sigma 10", "Clean input", "Time at 720p"],
        [[k, f"{v['impulse']:.1f} dB", f"{v['impulse_h264']:.1f} dB", f"{v['gaussian']:.1f} dB",
          "unchanged" if v["clean"] >= 60 else f"{v['clean']:.1f} dB",
          f"{v['ms']:.1f} ms" if v["ms"] else "-"] for k, v in results["denoisers"].items()])
    names = list(next(iter(results["throughput"].values())))
    blocks["throughput"] = md_table(
        ["Frame", *(f"`{n}`" if n in PRESETS else n[0].upper() + n[1:] for n in names)],
        [[k, *(f"{v[n]['total']:.0f} ms ({1000 / v[n]['total']:.0f} fps)" for n in names)]
         for k, v in results["throughput"].items()])
    m = results["machine"]
    blocks["machine"] = (f"Measured on {m['cpus']} CPU threads ({m['cpu']}), Python {m['python']}, "
                         f"OpenCV {m['opencv']}, NumPy {m['numpy']}, SciPy {m['scipy']}. No GPU.")
    return blocks


def inject(readme: Path, blocks: dict[str, str]) -> None:
    """Replace the text between <!-- bench:NAME --> and <!-- /bench --> markers."""
    text = readme.read_text(encoding="utf-8")
    for name, block in blocks.items():
        text = re.sub(rf"(<!-- bench:{name} -->\n).*?(\n<!-- /bench -->)",
                      lambda m: m.group(1) + block + m.group(2), text, flags=re.S)
    readme.write_text(text, encoding="utf-8")


def cpu_name() -> str:
    try:
        line = next(ln for ln in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in ln)
        return line.split(":", 1)[1].strip()
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def figure(path: Path) -> None:
    """README figure: each demo clip, damaged on the left and enhanced on the right."""
    scene, rows = HarbourScene(), []
    for name, damage in DEMOS.items():
        rng, enhancer = np.random.default_rng(4), VideoEnhancer(PRESETS[DEMO_PRESETS[name]])
        # Through H.264 first, so the picture shows what a real file gives.
        for dirty in through_h264([damage.apply(scene.frame(2.0 + i / 24), rng) for i in range(8)], crf=14):
            out = enhancer.process_frame(dirty).image
        mid = 480
        frame = out.copy()
        frame[:, :mid] = dirty[:, :mid]
        frame[:, mid - 1:mid + 1] = 236
        rows.append(frame[60:430])
    gap = np.full((8, 960, 3), 255, np.uint8)
    sheet = np.vstack([rows[0], gap, rows[1], gap, rows[2]])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="few frames, small sizes, write nothing")
    args = p.parse_args()
    frames, repeats = (3, 1) if args.quick else (24, 15)
    sizes = {"480p": SIZES["480p"]} if args.quick else SIZES
    results = {"machine": {"cpus": WORKERS, "cpu": cpu_name(), "python": platform.python_version(),
                           "opencv": cv2.__version__, "numpy": np.__version__, "scipy": scipy.__version__}}
    print("Recovery against a clean reference")
    results["recovery"] = recovery(frames)
    print("FFT speed")
    results["fft"] = fft_speed(sizes, repeats)
    print("Denoisers")
    results["denoisers"] = denoisers(repeats)
    print("Throughput")
    results["throughput"] = throughput(
        {k: v for k, v in sizes.items() if k != "2160p"}, repeats)
    blocks = render(results)
    for name, block in blocks.items():
        print(f"\n[{name}]\n{block}")
    if not args.quick:
        docs = ROOT / "docs"
        docs.mkdir(exist_ok=True)
        (docs / "benchmarks.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        figure(docs / "before_after.jpg")
        if (docs / "DETAILS.md").exists():
            inject(docs / "DETAILS.md", blocks)
        print("\nWrote docs/benchmarks.json, docs/before_after.jpg and the tables in docs/DETAILS.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
