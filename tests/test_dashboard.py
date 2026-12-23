"""Run the real Streamlit script headlessly, the way a visitor would use it."""
import os
import time
from pathlib import Path

import numpy as np
import pytest

from video_enhancer import read_photo

testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


def start():
    at = testing.AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    return at


def press(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, label
    return at


@pytest.fixture(scope="module")
def video_app():
    return press(start(), "Flickering video")


def test_photo_is_enhanced_without_further_clicks():
    at = press(start(), "Dark photo")
    assert at.session_state["diagnosis"].preset == "low_light"
    source, result = at.session_state["source"], at.session_state["result"]["path"]
    assert read_photo(result).image.mean() > read_photo(source["path"]).image.mean() + 20
    assert any("looks dark" in c.value for c in at.caption)


def test_changing_the_fix_changes_settings_and_result():
    at = press(start(), "Dark photo")
    first = at.session_state["result"]["key"]
    at.button_group(key="fix").set_value("Specks").run()
    assert not at.exception
    assert at.session_state["cfg_denoise"] == "amf" and at.session_state["result"]["key"] != first
    at.slider(key="cfg_strength").set_value(0.2).run()
    press(at, "Reset to the recommended settings")
    assert at.session_state["cfg_strength"] == pytest.approx(0.6)


def test_video_render_and_stale_notice(video_app):
    at = video_app
    assert any("flickers" in c.value for c in at.caption)
    press(at, "Enhance video")
    result = at.session_state["result"]["value"]
    assert len(result.records) == 120 and not any(b.label == "Enhance video" for b in at.button)
    at.slider(key="cfg_strength").set_value(0.3).run()
    assert any("changed the settings" in c.value for c in at.caption)
    at.slider(key="cfg_strength").set_value(0.6).run()  # going back restores the finished render
    assert not any(b.label == "Enhance video" for b in at.button)


@pytest.mark.parametrize("view", ["Steps", "Scopes", "Timeline"])
def test_details(video_app, view):
    at = video_app
    if "result" not in at.session_state:
        press(at, "Enhance video")
    at.toggle(key="details").set_value(True).run()
    next(g for g in at.button_group if "Scopes" in g.options).set_value(view).run()
    assert not at.exception


def test_use_another_file_deletes_everything():
    at = press(start(), "Dark photo")
    folder = at.session_state["source"]["path"].parent
    assert len(list(folder.iterdir())) == 3  # original, decoded pixels, result
    press(at, "Use another file")
    assert list(folder.iterdir()) == [] and "source" not in at.session_state


def test_sessions_are_private():
    a, b = press(start(), "Dark photo"), press(start(), "Dark photo")
    one, two = (x.session_state["source"]["path"] for x in (a, b))
    assert one.parent != two.parent and one.exists() and two.exists()
    if os.name == "posix":  # Windows ignores mode bits; its temp folder is already per user
        assert one.parent.stat().st_mode & 0o077 == 0


def test_expired_file_is_explained():
    at = press(start(), "Dark photo")
    at.session_state["source"]["path"].unlink()
    at.run()
    assert not at.exception and "deleted after a long break" in at.info[0].value


def test_idle_sessions_are_purged(tmp_path):
    import storage
    old, new = tmp_path / "old", tmp_path / "new"
    for folder in (old, new):
        folder.mkdir()
        np.save(folder / "x.npy", np.zeros(3))
    os.utime(old, (time.time() - 9999,) * 2)
    assert storage.purge_stale(tmp_path, ttl=3600) == 1
    assert not old.exists() and new.exists()
