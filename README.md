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

**Files, from the command line**

```bash
python scripts/enhance_cli.py photo.jpg -o better.jpg
python scripts/enhance_cli.py input.mp4 -o enhanced.mp4
```

More options and the Python version are in the [details](docs/DETAILS.md#command-line-and-python).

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

Each frame is denoised, brightened, given more local contrast and sharpened. Only lightness is changed after denoising. The [details](docs/DETAILS.md#how-it-works) explain each method and why I chose it.

## Results in short

- **Against a clean reference**, the full pipeline scores higher on PSNR than both original versions for all seven kinds of damage. For grain, blur and flicker, the untouched input still scores higher than the full pipeline.
- **Extra contrast and sharpening usually lower these scores.** They are there for looks. Use the `denoise_only` preset when you want to stay close to the original.
- **Blur is not repaired.** Sharpening cannot bring back lost detail.
- **The presets were tuned on the same clips**, so the scores compare versions and do not predict results on your footage.

[All result tables](docs/DETAILS.md#results), including denoisers, flicker and speed.

## Limitations

- Live mode uses quicker filters than file processing, so a few more specks and a little more grain remain.
- iPhone HEIC photos are not supported, and HDR video will look wrong.
- Only flicker across the whole picture is fixed, not rolling bands from mains lighting.
- Heavy grain can still shimmer, because each frame is denoised on its own.

[Full list](docs/DETAILS.md#limitations)

## More

[What changed from the first version](docs/DETAILS.md#what-changed-from-the-first-version) · [Project layout and tests](docs/DETAILS.md#project-layout) · [Deploying](docs/DETAILS.md#deploying) · [References](docs/DETAILS.md#references)

This is an individual project by Sunzid Ashraf Mahi, rebuilt from an earlier prototype.

## License

[MIT](LICENSE)
