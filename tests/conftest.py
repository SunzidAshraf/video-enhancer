import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in ("src", "scripts", "app"):
    sys.path.insert(0, str(ROOT / folder))

from video_enhancer.synthetic import HarbourScene
from video_enhancer.video_io import ffmpeg_path


@pytest.fixture(scope="session")
def scene() -> HarbourScene:
    return HarbourScene(480, 270)


@pytest.fixture(scope="session")
def clean(scene) -> np.ndarray:
    return scene.frame(1.0)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture(scope="session")
def make_clip(tmp_path_factory):
    """Build a small test video; audio is a tone that starts at ``beep_at`` seconds."""
    folder = tmp_path_factory.mktemp("clips")

    def build(name: str, size="320x180", rate="25", seconds=3, audio=True, beep_at=1.5, extra=()) -> Path:
        path = folder / name
        cmd = [ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i",
               f"testsrc2=size={size}:rate={rate}:duration={seconds}"]
        if audio:
            cmd += ["-f", "lavfi", "-i",
                    f"aevalsrc='if(gte(t,{beep_at}),0.5*sin(2*PI*440*t),0)':d={seconds}:s=48000"]
        subprocess.run([*cmd, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", *extra,
                        str(path)], check=True)
        return path
    return build
