"""End-to-end tests on real MP4 files: sync, size, colour, audio and the CLI."""
import json
import re
import subprocess

import cv2
import enhance_cli
import numpy as np
import pytest

from video_enhancer import PRESETS, VideoError, probe, process_video
from video_enhancer.synthetic import Degradation
from video_enhancer.video_io import (
    H264Writer,
    compose_compare,
    ffmpeg_path,
    fit_size,
    grab_frame,
    measure_flicker,
    read_frames,
)

PASSTHROUGH = PRESETS["denoise_only"].with_(denoise="none")


def audio_onset(path):
    """Seconds of silence before the test tone starts."""
    raw = subprocess.run([ffmpeg_path(), "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
                          "-ar", "8000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return int(np.argmax(np.abs(np.frombuffer(raw, np.float32)) > 0.1)) / 8000


@pytest.mark.parametrize("size,limit,expected", [
    ((1920, 1080), None, (1920, 1080)), ((3840, 2160), 720, (1280, 720)),
    ((1080, 1920), 720, (720, 1280)), ((640, 360), 720, (640, 360)), ((641, 361), None, (640, 360))])
def test_fit_size(size, limit, expected):
    assert fit_size(*size, limit) == expected


def test_trim_keeps_audio_in_sync(make_clip, tmp_path):
    src = make_clip("sync.mp4", beep_at=1.5)
    res = process_video(src, tmp_path / "o.mp4", start=0.8, duration=1.6, compare="split",
                        compare_path=tmp_path / "c.mp4", proxy_path=tmp_path / "p.mp4")
    info = probe(res.enhanced)
    assert res.audio == "kept" and info.has_audio
    assert len(res.records) == 40 and info.duration == pytest.approx(1.6, abs=0.08)
    assert audio_onset(res.enhanced) == pytest.approx(0.7, abs=0.05)
    assert probe(res.compare).has_audio and not probe(res.source_proxy).has_audio
    assert not list(tmp_path.glob(".render-*"))


def test_silent_source_and_audio_off(make_clip, tmp_path):
    silent = process_video(make_clip("silent.mp4", audio=False, seconds=1), tmp_path / "a.mp4")
    muted = process_video(make_clip("sync.mp4"), tmp_path / "b.mp4", duration=0.5, keep_audio=False)
    assert silent.audio == "none" and muted.audio == "off"
    assert not probe(muted.enhanced).has_audio


def test_1080p_is_not_padded_to_1088(make_clip, tmp_path):
    src = make_clip("hd.mp4", size="1920x1080", seconds=1)
    res = process_video(src, tmp_path / "o.mp4", duration=0.2)
    info = probe(res.enhanced)
    assert (info.width, info.height) == (1920, 1080)


def test_rotated_phone_video_is_upright(make_clip, tmp_path):
    plain = make_clip("plain.mp4", seconds=1)
    rotated = tmp_path / "rotated.mp4"
    subprocess.run([ffmpeg_path(), "-v", "error", "-display_rotation", "90", "-i", str(plain),
                    "-c", "copy", str(rotated)], check=True)
    res = process_video(rotated, tmp_path / "o.mp4", duration=0.4)
    assert (res.width, res.height) == (180, 320)


def test_seeked_frame_matches_the_render(make_clip):
    src = make_clip("sync.mp4")
    info = probe(src)
    sequence = list(read_frames(src, info, (320, 180)))
    assert len(sequence) == 75
    assert cv2.PSNR(grab_frame(src, info, (320, 180), 40 / 25), sequence[40]) > 45


@pytest.mark.parametrize("size", [(320, 180), (1280, 720)])
def test_colors_survive_the_round_trip(tmp_path, size):
    """Catches BT.601/BT.709 mix-ups, which shift saturated colours by 10+ levels."""
    w, h = size
    bars = [(40, 40, 200), (40, 170, 40), (190, 60, 40), (30, 190, 200), (128, 128, 128)]
    frame = np.zeros((h, w, 3), np.uint8)
    for i, color in enumerate(bars):
        frame[:, i * w // 5:(i + 1) * w // 5] = color
    writer = H264Writer(tmp_path / "in.mp4", size, 25, crf=8)
    for _ in range(5):
        writer.write(frame)
    writer.close()
    res = process_video(tmp_path / "in.mp4", tmp_path / "out.mp4", PASSTHROUGH, crf=8)
    out = grab_frame(res.enhanced, probe(res.enhanced), size, 0.1)
    for i, color in enumerate(bars):
        x = (2 * i + 1) * w // 10
        assert np.abs(out[h // 2, x].astype(int) - color).max() <= 5


def test_specks_smeared_by_compression_are_removed(tmp_path, scene, rng):
    """H.264 blurs impulses, so the plain filter that works on raw frames is not enough.

    Judged on the sky, where leftover specks are the only source of error.
    """
    damage, clean = Degradation("", salt_pepper=0.05), [scene.frame(i / 25) for i in range(6)]
    writer = H264Writer(tmp_path / "in.mp4", (480, 270), 25)
    for frame in clean:
        writer.write(damage.apply(frame, rng))
    writer.close()
    base, scores = PRESETS["denoise_only"].with_(denoise="amf"), {}
    for compressed in (False, True):
        out = process_video(tmp_path / "in.mp4", tmp_path / f"{compressed}.mp4",
                            base.with_(amf_compressed=compressed), crf=10).enhanced
        frames = list(read_frames(out, probe(out), (480, 270)))
        scores[compressed] = np.mean([cv2.PSNR(a[:60], b[:60]) for a, b in zip(clean, frames, strict=True)])
    assert scores[True] > scores[False] + 1.5


def test_metrics_export(make_clip, tmp_path):
    res = process_video(make_clip("sync.mp4"), tmp_path / "o.mp4", duration=0.4, metrics_every=3)
    res.write_csv(tmp_path / "m.csv")
    assert len((tmp_path / "m.csv").read_text().splitlines()) == len(res.records) + 1
    data = json.loads(res.to_json())
    assert data["summary"]["frames"] == 10
    assert [f["ssim_to_source"] is not None for f in data["frames"][:4]] == [True, False, False, True]


def test_errors_are_clear_and_leave_nothing_behind(make_clip, tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(VideoError, match="could not be decoded"):
        process_video(bad, tmp_path / "o.mp4")
    src = make_clip("sync.mp4")
    with pytest.raises(ValueError, match="start"):
        process_video(src, tmp_path / "o.mp4", start=99)
    with pytest.raises(ValueError, match="overwrite"):
        process_video(src, src)

    def cancel(done, total, elapsed):
        if done == 5:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        process_video(src, tmp_path / "o.mp4", progress=cancel)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.mp4"]


def test_disguised_playlists_cannot_read_other_files(make_clip, tmp_path):
    """FFmpeg detects formats by content, so a playlist named .mp4 is an attack."""
    target = make_clip("sync.mp4")
    (tmp_path / "secret.mp4").write_bytes(target.read_bytes())
    playlists = {"concat": "ffconcat version 1.0\nfile secret.mp4\n",
                 "hls": "#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\nsecret.mp4\n#EXT-X-ENDLIST\n"}
    for name, text in playlists.items():
        (tmp_path / f"{name}.mp4").write_text(text)
        with pytest.raises(VideoError, match="could not be decoded"):
            probe(tmp_path / f"{name}.mp4")


def test_recordings_without_a_duration(make_clip, tmp_path):
    """Browsers write WebM and Matroska recordings with no duration in the header."""
    src, live = make_clip("sync.mp4"), tmp_path / "live.mkv"
    subprocess.run([ffmpeg_path(), "-v", "error", "-i", str(src), "-c", "copy", "-f", "matroska", "-live", "1",
                    str(live)], check=True)
    assert probe(live).duration == pytest.approx(3.0, abs=0.15)


@pytest.mark.parametrize("rate,expected", [("30000/1001", 30000 / 1001), ("24000/1001", 24000 / 1001), ("25", 25)])
def test_broadcast_rates_are_exact(make_clip, rate, expected):
    clip = make_clip(f"rate{rate[:5]}.mp4", rate=rate, seconds=1, audio=False)
    assert probe(clip).fps == pytest.approx(expected, abs=1e-6)


def test_flicker_is_measured(make_clip, tmp_path, scene, rng):
    writer = H264Writer(tmp_path / "f.mp4", (480, 270), 25)
    for i in range(20):
        writer.write(Degradation("", flicker=0.07).apply(scene.frame(i / 25), rng))
    writer.close()
    assert measure_flicker(tmp_path / "f.mp4") > 5


def test_compare_layouts(clean):
    other = 255 - clean
    assert compose_compare(clean, other, "side").shape == (270, 960, 3)
    split = compose_compare(clean, other, "split")
    np.testing.assert_array_equal(split[200, :200], clean[200, :200])
    np.testing.assert_array_equal(split[200, 280:], other[200, 280:])


def test_cli(make_clip, tmp_path, capsys):
    src, out = make_clip("sync.mp4"), tmp_path / "cli.mp4"
    args = [str(src), "-o", str(out), "--preset", "low_light", "--duration", "0.4", "--no-clahe",
            "--compare", "side", "--metrics", str(tmp_path / "m.json")]
    assert enhance_cli.main(args) == 0
    assert out.exists() and (tmp_path / "cli_compare.mp4").exists()
    config = json.loads((tmp_path / "m.json").read_text())["config"]
    assert config["clahe"] is False and config["exposure_low"] == PRESETS["low_light"].exposure_low
    assert re.search(r"10 frames at 25 fps, audio: kept", capsys.readouterr().out)
    with pytest.raises(SystemExit):  # refuses to overwrite
        enhance_cli.main(args)
    assert enhance_cli.main([str(tmp_path / "missing.mp4"), "-o", str(tmp_path / "x.mp4")]) == 1
