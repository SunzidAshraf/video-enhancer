# Enhancement Lab: real-time video enhancer

[![CI](https://github.com/SunzidAshraf/video-enhancer/actions/workflows/ci.yml/badge.svg)](https://github.com/SunzidAshraf/video-enhancer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Live app](https://img.shields.io/badge/live_app-try_it_now-brightgreen.svg)](https://sunzid-video-enhancer.streamlit.app/)

**[Try the live app](https://sunzid-video-enhancer.streamlit.app/)**: add a photo or a short video, or pick a sample. No sign-up and nothing to install. If the app is asleep, wake it with the button on the page. Webcam mode runs on your own computer; see [Live mode](#run-it-yourself).

**Fix dark, noisy or flickering video live from a webcam, or add a photo or video file and download the result.** The app measures what is wrong and picks the settings itself. It uses classical image processing only: no neural network and no GPU.

![A dark photo, before on the left and after on the right, with one small panel of settings](docs/dashboard.jpg)

## What it does

- **Live:** enhances a webcam or a playing video in real time, with a before/after view.
- **Photos:** JPEG, PNG, WebP, BMP and TIFF. Keeps transparency and colour profile, and removes location data.
- **Videos:** MP4, MOV, MKV, AVI and WebM. Keeps the sound in sync, steadies flickering brightness, and can export a split-screen before/after clip.
- **Automatic:** detects darkness, grain, specks and flicker, then explains its choice in one sentence.
- **Open about its work:** an optional view shows every processing step, what it changed, and how long it took.

![Three demo clips, damaged on the left and enhanced on the right](docs/before_after.jpg)

*Damaged input on the left of the line, result on the right. All demo footage is drawn in code, so the clean original is known exactly.*

## Engineering highlights

- **Real-time on an ordinary laptop:** 720p at 30 frames per second on an Intel i5-13420H, with no GPU. It always works on the newest frame and lowers the resolution by itself when the computer is busy.
- **About twice as fast as the first version at 1080p** with the default preset, while fixing its colour noise, flicker and border artefacts.
- **Cuts measured flicker from 14.9% to 0.8%** by stabilising brightness the way a video stabiliser handles camera shake.
- **Measured against ground truth**, including after H.264 compression. The results also show where the pipeline does *not* help.
- **Built for strangers' files:** FFmpeg may open only real video containers (a playlist renamed to `.mp4` could otherwise read other files on the server), sizes are limited before decoding, sessions are isolated, and heavy work is queued.
- **Checked automatically:** 169 tests, linting, type checks and a Docker start-up test run on every push. Tests compare the fast adaptive median with a textbook per-pixel version and the FFT sharpener with an independent spatial one.

## Run it yourself

Needs Python 3.11 or newer. FFmpeg is used if installed; otherwise a bundled copy is.

```bash
git clone https://github.com/SunzidAshraf/video-enhancer.git
cd video-enhancer
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

**Live mode**

```bash
python scripts/live.py                        # webcam
python scripts/live.py --source holiday.mp4   # a video file, played in a loop
python scripts/live.py --demo "Faulty sensor" # generated footage, no camera needed
```

The picture opens in your browser. It is served to your own computer only; nothing is recorded or sent anywhere.

![Live mode on dark footage: original on the left, enhanced on the right](docs/live.jpg)

**Command line for files**

```bash
python scripts/enhance_cli.py photo.jpg -o better.jpg
python scripts/enhance_cli.py input.mp4 -o enhanced.mp4
python scripts/enhance_cli.py input.mp4 -o out.mp4 --preset low_light --max-height 720
python scripts/enhance_cli.py input.mp4 -o out.mp4 --start 5 --duration 10 --compare split --metrics out.csv
```

**Python** (after `pip install -e .`)

```python
from pathlib import Path
from video_enhancer import PRESETS, diagnose, encode_photo, enhance_photo, process_video, read_photo

photo = read_photo("photo.jpg")
found = diagnose(photo.image)
print(found.summary)
result = enhance_photo(photo, PRESETS[found.preset])
Path("better.jpg").write_bytes(encode_photo(result))

process_video("input.mp4", "enhanced.mp4", PRESETS["low_light"], max_short_side=720)
```

## How it works

```mermaid
flowchart LR
    IN[Photo or video frame] --> Q[Diagnose<br/>choose preset]
    Q --> D[Denoise<br/>B, G, R]
    D --> LAB[BGR to LAB]
    LAB -->|L| E[Exposure<br/>gain + gamma]
    E --> C[Local contrast<br/>CLAHE]
    C --> S[Sharpen<br/>rfft2]
    S --> M[Mix with<br/>denoised L]
    LAB -->|A, B untouched| R[LAB to BGR]
    M --> R
    R --> OUT[Photo, or MP4<br/>with original audio]
    LAB -. thumbnail of L .-> T[Temporal stabiliser]
    T -. gain, gamma .-> E
```

| Stage | Method | Why |
| --- | --- | --- |
| Denoise | Bilateral by default; adaptive median, non-local means, plain median or off | Grain and dead pixels need different filters (see the table below) |
| Exposure | One 256-entry table: `255 * (gain * in / 255) ** (1 / gamma)` | Gamma above 1 brightens, below 1 darkens, everywhere in the project |
| Local contrast | CLAHE with near-square tiles of at least 32 pixels | Global equalisation over-stretches scenes that have large flat areas |
| Sharpen | `H = 1 + k * (1 - exp(-D² / 2D₀²))`, D in cycles per pixel | One real FFT round trip, isotropic at any aspect ratio |
| Mix | `strength * enhanced + (1 - strength) * denoised` | Blending with the raw frame would put the noise back |

### Removing flicker

Smoothing gamma with a moving average does not remove flicker: a steady gamma passes the jitter straight through. I measured that, so the stabiliser works differently:

1. Estimate the brightness step between two frames as the **median per-pixel log ratio** on a 64x36 thumbnail. A moving object covers a minority of pixels, so it does not affect the median.
2. Add the steps up into a brightness path and smooth that path with an EMA.
3. Correct each frame by the gap between the smooth and the actual path, limited to 35%.
4. Choose gamma from an EMA of the steadied scene level, and only when the scene is outside a well-exposed band.

Scene cuts reset the state, so a bright scene never bleeds into a dark one.

### Choosing settings automatically

| Problem | How it is measured |
| --- | --- |
| Darkness | Median brightness |
| Grain | Median residual after a 5x5 median filter, in the calmest half of the picture |
| Specks | Share of strong residuals that stand alone in calm surroundings. Grass and fur also have strong residuals, but theirs come in clusters |
| Flicker | Jitter of average brightness over the first two seconds |

The limits were set on 17 test pictures with eight kinds of damage, where speck detection made no mistakes. Very rough texture, such as close-up grass, can still be read as grain.

## Results

<!-- bench:machine -->
Measured on 2 CPU threads (Intel(R) Xeon(R) Processor @ 2.10GHz), Python 3.13.18, OpenCV 5.0.0, NumPy 2.5.3, SciPy 1.18.1. No GPU.
<!-- /bench -->
Reproduce everything with `python scripts/run_benchmarks.py` (about three minutes; needs `requirements-dev.txt`).

### Recovery against a clean reference

Clean clips are damaged in a known way, enhanced, then compared with the undamaged original. There are five: four photographs bundled with scikit-image, panned to make 24-frame clips, and the procedural harbour scene. Columns switch stages on one at a time. Each row uses the preset meant for that damage. Higher is better.

**PSNR (dB)**

<!-- bench:recovery-psnr -->
| Damage | Damaged input | Original app.py | Original project.py | + denoise | + exposure | + contrast | + sharpen (full) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Salt and pepper, 5% | 18.0 | 18.7 | 14.0 | **32.3** | 30.6 | 25.8 | 25.3 |
| Salt and pepper, 5%, then H.264 | 20.9 | 22.1 | 15.1 | **28.5** | 27.2 | 24.1 | 23.6 |
| Gaussian noise, sigma 10 | 28.3 | 22.7 | 15.2 | **34.3** | 31.9 | 25.6 | 25.3 |
| Underexposed + noise | 13.2 | 15.4 | 15.0 | 13.2 | **22.0** | 21.0 | 20.4 |
| Low contrast | 18.5 | 18.2 | 15.2 | 18.4 | 18.4 | 18.8 | **18.9** |
| Soft focus, sigma 1.2 | **29.0** | 23.7 | 15.2 | 28.6 | 27.2 | 24.3 | 24.2 |
| Flicker, 7% | **34.9** | 24.0 | 15.4 | 32.6 | 31.0 | 25.9 | 24.8 |
<!-- /bench -->

**SSIM**

<!-- bench:recovery-ssim -->
| Damage | Damaged input | Original app.py | Original project.py | + denoise | + exposure | + contrast | + sharpen (full) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Salt and pepper, 5% | 0.402 | 0.736 | 0.600 | **0.969** | 0.962 | 0.931 | 0.918 |
| Salt and pepper, 5%, then H.264 | 0.408 | 0.666 | 0.589 | **0.814** | 0.804 | 0.721 | 0.684 |
| Gaussian noise, sigma 10 | 0.761 | 0.746 | 0.592 | **0.926** | 0.919 | 0.883 | 0.876 |
| Underexposed + noise | 0.601 | 0.679 | 0.651 | 0.583 | **0.882** | 0.841 | 0.811 |
| Low contrast | 0.822 | 0.836 | 0.770 | 0.774 | 0.774 | 0.849 | **0.867** |
| Soft focus, sigma 1.2 | **0.879** | 0.860 | 0.695 | 0.859 | 0.853 | 0.852 | 0.858 |
| Flicker, 7% | **0.995** | 0.900 | 0.753 | 0.979 | 0.972 | 0.942 | 0.922 |
<!-- /bench -->

How to read this:

- **The full pipeline beats both original versions on PSNR in every row.** On SSIM it does so in every row but soft focus, where the original app is level with it.
- **Contrast and sharpening usually *lower* these scores.** They push the picture past the reference on purpose, because viewers tend to prefer it. They only help when contrast was lost in the first place. If you want fidelity, use the `denoise_only` preset.
- **Soft focus is not repaired.** Sharpening raises edge contrast, but it cannot restore detail that blur destroyed.
- **The presets were tuned on these same clips**, so treat the scores as a comparison between variants, not as a forecast for your footage.

### Flicker

Random 7% exposure error per frame. The figure is the RMS second difference of average brightness.

<!-- bench:flicker -->
|  | Damaged input | Original app.py | Original project.py | + denoise | + exposure | + contrast | + sharpen (full) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flicker (lower is steadier) | 14.93% | 10.59% | 0.51% | 14.93% | 0.71% | 0.81% | 0.82% |
<!-- /bench -->

The original script also scores low here, but only because global equalisation forces every frame to the same histogram. Its PSNR above shows the cost.

### Choosing a denoiser

<!-- bench:denoisers -->
| Filter | Salt and pepper 5% | Same, after H.264 | Gaussian sigma 10 | Clean input | Time at 720p |
| --- | ---: | ---: | ---: | ---: | ---: |
| No filter | 18.0 dB | 20.6 dB | 28.3 dB | unchanged | - |
| AMF, colour | 34.1 dB | 25.9 dB | 28.1 dB | 34.8 dB | 20.7 ms |
| AMF, colour, smeared specks | 31.5 dB | 28.6 dB | 28.6 dB | 31.7 dB | 46.6 ms |
| AMF, L only | 19.4 dB | 25.5 dB | 27.3 dB | 34.9 dB | 13.8 ms |
| AMF textbook, colour | 33.3 dB | 26.1 dB | 29.2 dB | 33.4 dB | 17.4 ms |
| Median 3x3 | 29.8 dB | 27.2 dB | 28.8 dB | 30.2 dB | 0.5 ms |
| Bilateral | 18.1 dB | 20.9 dB | 32.9 dB | 41.3 dB | 5.6 ms |
| Non-local means | 19.4 dB | 21.7 dB | 32.1 dB | 32.9 dB | 553.1 ms |
<!-- /bench -->

- **Test on compressed video, not raw frames.** On raw frames the adaptive median looks nearly perfect. H.264 smears each speck into its neighbours and halves the colour resolution, so the filter no longer sees isolated pixels and loses about 8 dB. The "smeared specks" option adds a second pass and a half-resolution colour clean-up, and wins back almost 3 dB on average. The `impulse_noise` preset turns it on, because real files are compressed.
- On raw frames, filtering L alone (as the first version did) costs about 15 dB, because coloured specks stay behind. After compression the gap nearly closes.
- The textbook adaptive median also alters clean texture. Replacing a pixel only when it differs from the median by more than 20 levels protects clean video, at a small cost on compressed specks.

### Frequency-domain sharpening

<!-- bench:fft -->
| Frame | Original `fft2` | `rfft2`, 1 thread | New stage (`rfft2`, padded, threaded) | Speedup vs original | Spatial Gaussian |
| --- | ---: | ---: | ---: | ---: | ---: |
| 480p | 18.0 ms | 5.3 ms | 3.7 ms | **4.9x** | 2.3 ms |
| 720p | 38.4 ms | 8.2 ms | 11.5 ms | **3.3x** | 7.7 ms |
| 1080p | 106.4 ms | 18.4 ms | 21.8 ms | **4.9x** | 9.2 ms |
| 2160p | 572.2 ms | 92.8 ms | 92.8 ms | **6.2x** | 46.5 ms |
<!-- /bench -->

The new stage is timed with the border padding and conversions the original skipped. **A spatial Gaussian gives the same result faster.** At this kernel size an FFT is not the best engineering choice; I kept it because the transfer function can be inspected and changed directly, and I use the spatial version as a test of correctness.

### Speed

Enhancement only, without decoding or encoding.

<!-- bench:throughput -->
| Frame | Original app.py | `balanced` | `low_light` | `grainy` | `impulse_noise` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 480p | 23 ms (44 fps) | 14 ms (69 fps) | 31 ms (32 fps) | 32 ms (31 fps) | 32 ms (31 fps) |
| 720p | 52 ms (19 fps) | 30 ms (34 fps) | 49 ms (20 fps) | 50 ms (20 fps) | 70 ms (14 fps) |
| 1080p | 123 ms (8 fps) | 55 ms (18 fps) | 101 ms (10 fps) | 98 ms (10 fps) | 167 ms (6 fps) |
<!-- /bench -->

On this two-thread machine `balanced` keeps up with 24 fps video at 720p but not at 1080p. `impulse_noise` filters twice and is slower than the original app. The dashboard also encodes three videos and computes metrics, so it renders more slowly than this.

### Live mode

<!-- live table: python scripts/benchmark_live.py -->
| Footage (720p, 30 fps) | Shown | Delay | Working size |
| --- | ---: | ---: | ---: |
| Underexposed at dusk | 30 fps | 14 ms | 720p |
| Faulty sensor | 30 fps | 13 ms | 720p |
| Flickering exposure | 30 fps | 14 ms | 720p |

Intel i5-13420H laptop on battery, Windows 11, Python 3.14, no GPU. Frames arrive at 30 per second, as from a 720p webcam. Delay is the time from receiving a frame to having the finished picture; the camera and the browser add their own. With other heavy programs open, the same laptop dropped to 360p-540p to stay between 26 and 30 fps.

Live mode swaps three steps for quicker ones: a 3x3 median instead of the two-pass adaptive median, a smaller bilateral filter, and whole-number sharpening that stays within one level of the Fourier version. Encoding runs beside the enhancer, so the two overlap.

## What changed from the first version

This began as a Digital Image Processing course project (CSE438, East West University, Spring 2026) by Sunzid Ashraf Mahi, Md. Imran Hossain and Md Moon Rahman Nayem. That prototype had two scripts that had drifted apart. I then rebuilt it around one tested package.

| Problem in the prototype | Fix |
| --- | --- |
| Two different pipelines in `app.py` and `project.py` | One `VideoEnhancer`, shared by the app, CLI, tests and benchmarks |
| `project.py` shipped with boost 0, which reduced output to 55% brightness | Validated config with working defaults |
| Min-max scaling cancelled the sharpening boost completely | High-frequency emphasis without rescaling; a test checks that the amount matters |
| High-pass cutoff differed by 1.8x between the two axes on 16:9 video, and opposite borders bled into each other | Isotropic mask and reflect padding |
| Noise removed from L only, then 30% of the raw frame blended back in | Colour denoising, and mixing with the denoised frame |
| Gamma comment stated the opposite of what the code did | One documented convention, with a test |
| 1080p exports stretched to 1088 rows | FFmpeg pipe with exact, even dimensions |
| "Real-time" in name only: files were processed first and shown later | A live mode that keeps up with a camera |
| Audio dropped | Original audio trimmed and remuxed (`-c:v copy -c:a aac`) |
| All visitors shared one temp file | Private `uuid4` folder per session, deleted after two idle hours or on request |
| A dashboard full of technical controls | Automatic settings, with the controls in an optional section |
| Heatmap stretched every frame to full scale, in JET | Fixed scale in levels, in INFERNO |

## Project layout

```
src/video_enhancer/
  config.py        every setting, validated, plus presets
  analyze.py       finds darkness, grain, specks and flicker
  filters.py       denoisers, tone table, CLAHE, FFT sharpening
  temporal.py      flicker removal and auto gamma
  pipeline.py      VideoEnhancer: the single pipeline for photos and video
  image_io.py      photo decoding and encoding
  video_io.py      FFmpeg decoding, encoding, audio and comparison videos
  live.py          live mode: newest-frame reader, speed control, session
  metrics.py       PSNR, SSIM, flicker
  diagnostics.py   heatmap, spectra, histograms
  synthetic.py     demo footage and controlled damage
app/               dashboard.py (pages), storage.py (sessions, queue), viewer.py, details.py, charts.py
scripts/           live.py, enhance_cli.py, benchmarks, frozen original baselines
tests/             filters, photos, real video files, live mode, command line and web app
```

```bash
pip install -r requirements-dev.txt
ruff check . && mypy && pytest --cov
```

## Deploying

**Streamlit Community Cloud** (this is how the [live app](https://sunzid-video-enhancer.streamlit.app/) is hosted)

1. Push this folder to a public GitHub repository.
2. On [share.streamlit.io](https://share.streamlit.io), choose **Create app** and pick the repository.
3. Set the file path to `app/dashboard.py`, choose an address, and deploy.

`requirements.txt` and `packages.txt` are installed automatically. Live mode needs a camera on the same computer, so it is not part of the hosted app. Apps without visitors go to sleep after about 12 hours; anyone can wake them from the page.

**Docker host:** `docker build -t enhancement-lab . && docker run -p 8501:8501 enhancement-lab`

**Hugging Face Spaces:** the `Dockerfile` is ready; add the [Spaces settings](https://huggingface.co/docs/hub/spaces-config-reference) (`sdk: docker`, `app_port: 8501`) at the top of this file. Check current pricing first, as Docker Spaces may need a paid plan.

| Variable | Default | Effect |
| --- | --- | --- |
| `MAX_PHOTO_MEGAPIXELS` | 16 | Larger photos are scaled down to this |
| `MAX_VIDEO_HEIGHT` | 1080 | Short side of the largest video export |
| `MAX_CLIP_SECONDS` | 30 | Longest clip per render |
| `MAX_PARALLEL_JOBS` | 1 | Heavy jobs at once across all visitors; others wait |

Uploads are limited to 100 MB in `.streamlit/config.toml`. In testing, the server peaked at about 780 MB of memory with a 49-megapixel photo and two visitors rendering video.

## Limitations

- **Live mode uses quicker filters** than file processing, so a few more specks and a little more grain remain.
- **iPhone HEIC photos are not supported.** Convert them to JPEG first.
- **Photos are saved with 8 bits per channel**, so 16-bit files lose depth.
- **SSIM in the app compares with the original.** It shows how much changed, not how good the result is.
- **Strong brightening looks less saturated**, because L rises while A and B stay fixed.
- **Colour is exact in LAB, not in the final file.** Converting back to BGR clips colours that do not fit, and H.264 stores colour at half resolution.
- **Only global flicker is corrected.** Rolling bands from mains lighting are not.
- **Denoising is per frame.** It does not use neighbouring frames, so heavy grain can still shimmer and a few compressed specks remain.
- **HDR video is not tone-mapped** and will look wrong. Variable frame rate is converted to constant, capped at 60 fps.

## References

1. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.
2. H. Hwang and R. A. Haddad, "Adaptive median filters: new algorithms and results," *IEEE Trans. Image Process.*, 1995.
3. K. Zuiderveld, "Contrast limited adaptive histogram equalization," *Graphics Gems IV*, 1994.
4. C. Tomasi and R. Manduchi, "Bilateral filtering for gray and color images," *ICCV*, 1998.
5. Z. Wang et al., "Image quality assessment: from error visibility to structural similarity," *IEEE Trans. Image Process.*, 2004.

## License

[MIT](LICENSE)
