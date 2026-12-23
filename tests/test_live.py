"""Live mode: newest-frame reading, speed control, and the local web page."""
import http.client
import json
import threading
import time

import cv2
import live as live_script
import numpy as np
import pytest

from video_enhancer.filters import sharpen_fft, sharpen_live
from video_enhancer.live import LiveSession, LiveSource, SpeedController
from video_enhancer.video_io import VideoError


class FakeCapture:
    """A camera that delivers ``count`` numbered frames and then ends."""

    def __init__(self, count=10_000, delay=0.002, size=(180, 320)):
        self.count, self.delay, self.size, self.released = count, delay, size, False
        self.sent = 0

    def read(self):
        if self.sent >= self.count:
            return False, None
        time.sleep(self.delay)
        self.sent += 1
        return True, np.full((*self.size, 3), 40 + self.sent % 5, np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def camera():
    capture = FakeCapture()
    source = LiveSource(lambda: capture, fps=30, paced=False)
    yield source, capture
    source.stop()


def wait_for(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_a_slow_reader_gets_the_newest_frame_not_a_queue(camera):
    source, _ = camera
    source.start()
    first = source.newer_than(0)
    time.sleep(0.2)
    second = source.newer_than(first.number)
    assert second.number > first.number + 5
    assert time.perf_counter() - second.captured < 0.1


def test_camera_is_released_and_failure_is_reported():
    capture = FakeCapture(count=3)
    source = LiveSource(lambda: capture, fps=30, paced=False)
    source.start()
    wait_for(lambda: source.error)
    assert "stopped sending" in source.error
    source.stop()
    assert capture.released


def test_file_plays_at_its_own_speed_and_loops(make_clip):
    source = LiveSource.file(make_clip("live.mp4", rate="25", seconds=1, audio=False))
    assert source.fps == pytest.approx(25)
    source.start()
    first = source.newer_than(0)
    time.sleep(1.6)  # longer than the clip, so it must have started again
    last = source.newer_than(first.number)
    source.stop()
    assert 25 < last.number <= 48


def test_missing_file_gives_a_clear_error(tmp_path):
    with pytest.raises(VideoError, match="could not be opened"):
        LiveSource.file(tmp_path / "nothing.mp4")


@pytest.mark.parametrize("fps", [0.0, -1.0, float("nan"), float("inf"), 1000.0])
def test_odd_frame_rates_are_kept_in_range(fps):
    assert 1 <= LiveSource(FakeCapture, fps, paced=False).fps <= 30


def test_speed_controller_shrinks_when_slow_and_grows_only_when_calm():
    control = SpeedController(fps=25, largest=720)  # 40 ms per frame
    assert control.size == 720
    for _ in range(5):
        control.update(45)
    assert control.size == 540
    for _ in range(200):
        control.update(30)  # fits now, but 720 would not
    assert control.size == 540
    for _ in range(60):
        control.update(5)
    assert control.size == 540  # not calm for long enough yet
    for _ in range(60):
        control.update(5)
    assert control.size == 720


def test_speed_controller_jumps_straight_to_a_size_that_fits():
    control = SpeedController(fps=25, largest=1080)
    for _ in range(5):
        control.update(80)
    assert control.size == 480


def test_speed_controller_waits_longer_after_growing_too_soon():
    control = SpeedController(fps=25, largest=720)

    def frames_until(size, milliseconds):
        for count in range(1, 1000):
            if control.update(milliseconds) == size:
                return count
        raise AssertionError

    frames_until(540, 45)
    first = frames_until(720, 10)
    frames_until(540, 45)
    assert frames_until(720, 10) > first + 60


def test_live_sharpening_matches_the_fourier_version(clean):
    luma = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    assert cv2.absdiff(sharpen_live(luma, 0.3), sharpen_fft(luma, 0.3)).max() <= 1


def test_speed_controller_ignores_one_slow_frame_and_has_a_floor():
    control = SpeedController(fps=25, largest=720)
    for i in range(60):
        control.update(500 if i == 30 else 25)
    assert control.size == 720
    for _ in range(300):
        control.update(1000)
    assert control.size == 360


def test_session_enhances_and_switches_views(camera):
    source, _ = camera
    session = LiveSession(source, view="original")
    session.start()
    try:
        number, original = session.next_jpeg(0, 10)
        wait_for(lambda: "dark" in session.stats()["summary"])
        session.choose(view="enhanced")
        wait_for(lambda: session.stats()["view"] == "enhanced")
        number = session.stats()["frames"] + 5
        wait_for(lambda: session.stats()["frames"] > number)
        _, enhanced = session.next_jpeg(number, 10)
        brightness = [cv2.imdecode(np.frombuffer(j, np.uint8), 1).mean() for j in (original, enhanced)]
        assert brightness[1] > brightness[0] * 1.3
        stats = session.stats()
        assert (stats["width"], stats["height"]) == (320, 180)
        assert stats["fps"] > 0 and stats["delay_ms"] > 0
    finally:
        session.stop()
    assert not session.running


def test_specks_are_removed_even_when_the_picture_is_shrunk(rng):
    frame = np.full((720, 1280, 3), 120, np.uint8)
    specks = rng.random((720, 1280))
    frame[specks < 0.02], frame[specks > 0.98] = 0, 255
    capture = FakeCapture()
    capture.read = lambda: (time.sleep(0.01) or True, frame)
    source = LiveSource(lambda: capture, fps=30, paced=False)
    session = LiveSession(source, preset="impulse_noise", view="enhanced", largest=360)
    session.start()
    try:
        _, jpeg = session.next_jpeg(3, 10)
    finally:
        session.stop()
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), 0).std() < 2


def test_unknown_choices_are_refused(camera):
    with pytest.raises(ValueError, match="preset"):
        LiveSession(camera[0], preset="magic")
    with pytest.raises(ValueError, match="view"):
        LiveSession(camera[0], view="upside-down")


@pytest.fixture
def server(camera):
    session = LiveSession(camera[0])
    session.start()
    httpd = live_script.LiveServer(session, 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    session.stop()
    httpd.server_close()


def call(server, method, path, body=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    connection.request(method, path, body, headers)
    return connection.getresponse()


def test_page_stats_and_choices(server):
    page = call(server, "GET", "/")
    assert page.status == 200 and b"/stream" in page.read()
    assert call(server, "POST", "/choose", json.dumps({"view": "enhanced", "preset": "grainy"})).status == 204
    stats = json.loads(call(server, "GET", "/stats").read())
    assert (stats["view"], stats["preset"]) == ("enhanced", "grainy")
    for bad in ("{", "[]", '{"view": "x"}', '{"preset": 5}'):
        assert call(server, "POST", "/choose", bad).status == 400
    assert call(server, "GET", "/secret").status == 404


def test_stream_sends_real_pictures(server):
    reply = call(server, "GET", "/stream")
    data = reply.read(60_000)
    start = data.index(b"\xff\xd8")
    assert cv2.imdecode(np.frombuffer(data[start:data.index(b"--frame", start)], np.uint8), 1) is not None
    reply.close()


def test_other_websites_cannot_reach_the_camera(server):
    assert call(server, "GET", "/stream", Host="evil.example").status == 403
    assert call(server, "GET", "/stream", **{"Sec-Fetch-Site": "cross-site"}).status == 403
    assert call(server, "POST", "/stop", Origin="http://evil.example").status == 403


def test_stop_button_ends_the_program(make_clip, capsys):
    clip = make_clip("stop.mp4", seconds=1, audio=False)
    result = []
    port = 18643
    thread = threading.Thread(target=lambda: result.append(
        live_script.main(["--source", str(clip), "--port", str(port), "--no-browser"])))
    thread.start()

    def stop():
        try:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            connection.request("POST", "/stop")
            return connection.getresponse().status == 204
        except ConnectionRefusedError:
            return False

    wait_for(stop)
    thread.join(10)
    assert result == [0]
    assert "Stopped." in capsys.readouterr().out
