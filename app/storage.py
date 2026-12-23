"""Private per-visitor files, automatic clean-up and the shared processing queue."""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import streamlit as st

logger = logging.getLogger("enhancer.app")

WORK_ROOT = Path(tempfile.gettempdir()) / "video-enhancer"
SESSION_TTL = 2 * 3600
MAX_PARALLEL_JOBS = int(os.environ.get("MAX_PARALLEL_JOBS", 1))


def purge_stale(root: Path = WORK_ROOT, ttl: float = SESSION_TTL) -> int:
    """Delete session folders idle for longer than ``ttl`` seconds."""
    removed = 0
    if root.is_dir():
        for folder in root.iterdir():
            try:
                if folder.is_dir() and folder.stat().st_mtime < time.time() - ttl:
                    shutil.rmtree(folder, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
    return removed


@st.cache_resource
def start_cleaner() -> threading.Thread:
    """One background thread per server, so files go even when nobody visits."""
    def loop() -> None:
        while True:
            count = purge_stale()
            if count:
                logger.info("removed %d idle session(s)", count)
            time.sleep(600)
    thread = threading.Thread(target=loop, name="session-cleaner", daemon=True)
    thread.start()
    return thread


def session_dir() -> Path:
    """A randomly named folder that only this browser session knows."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
    path = WORK_ROOT / st.session_state.session_id
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.utime(path)
    return path


def clear_session_files(pattern: str = "*") -> None:
    for old in session_dir().glob(pattern):
        if old.is_file():
            old.unlink(missing_ok=True)
        else:
            shutil.rmtree(old, ignore_errors=True)


@st.cache_resource
def _slots() -> threading.BoundedSemaphore:
    return threading.BoundedSemaphore(MAX_PARALLEL_JOBS)


@contextmanager
def job_slot(on_wait: Callable[[], object]) -> Iterator[None]:
    """Run heavy work one job at a time, so a small host is never overwhelmed."""
    slots = _slots()
    if not slots.acquire(timeout=0.3):
        on_wait()
        while not slots.acquire(timeout=1.0):
            on_wait()
    try:
        yield
    finally:
        slots.release()
