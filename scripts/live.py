#!/usr/bin/env python3
"""Enhance your webcam, or a playing video, in real time.

    python scripts/live.py                       webcam
    python scripts/live.py --source holiday.mp4  video file, played in a loop
    python scripts/live.py --demo "Faulty sensor"

The picture opens in your browser. It is served to this computer only: nothing is
recorded, saved or sent anywhere.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from video_enhancer.config import PRESETS
from video_enhancer.live import SIZES, LiveSession, LiveSource
from video_enhancer.synthetic import DEMOS, write_demo
from video_enhancer.video_io import VideoError

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Enhancement Lab: live</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; display: flex; flex-direction: column; background: #1e1e1e; color: #ededed;
         font: 16px/1.5 system-ui, "Segoe UI", sans-serif; }
  main { flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; padding: 16px; }
  /* A fixed box, so the picture keeps its place when the working size changes. */
  img { display: block; width: 100%; height: calc(100vh - 150px); object-fit: contain; }
  footer { display: flex; flex-wrap: wrap; gap: 12px 24px; align-items: center; padding: 14px 20px;
           background: #2a2a2a; border-top: 1px solid #444; }
  fieldset { display: flex; margin: 0; padding: 0; border: 0; }
  legend { position: absolute; clip-path: inset(50%); }
  fieldset label { padding: 6px 14px; border: 1px solid #555; margin-left: -1px; cursor: pointer; }
  fieldset label:first-of-type { border-radius: 6px 0 0 6px; margin-left: 0; }
  fieldset label:last-of-type { border-radius: 0 6px 6px 0; }
  fieldset label:has(:checked) { background: #4f9be0; color: #111; }
  fieldset label:has(:focus-visible), select:focus-visible, button:focus-visible { outline: 2px solid #fff;
           outline-offset: 2px; }
  fieldset input { position: absolute; opacity: 0; }
  select, button { font: inherit; color: inherit; background: #1e1e1e; border: 1px solid #555; border-radius: 6px;
                   padding: 6px 12px; }
  button { cursor: pointer; }
  #numbers { margin-left: auto; font-variant-numeric: tabular-nums; }
  #note { flex-basis: 100%; color: #bdbdbd; min-height: 1.5em; }
</style>
</head>
<body>
<main><img id="picture" src="/stream" alt="Live picture, original on the left and enhanced on the right"></main>
<footer>
  <fieldset id="view"><legend>View</legend>
    <label><input type="radio" name="view" value="split" checked>Compare</label>
    <label><input type="radio" name="view" value="enhanced">Enhanced</label>
    <label><input type="radio" name="view" value="original">Original</label>
  </fieldset>
  <label>Fix <select id="preset">
    <option value="auto">Auto</option>
    <option value="low_light">Too dark</option>
    <option value="grainy">Grainy</option>
    <option value="impulse_noise">Specks</option>
    <option value="balanced">Dull</option>
    <option value="denoise_only">Only remove noise</option>
  </select></label>
  <button id="stop" type="button">Stop</button>
  <span id="numbers"></span>
  <span id="note" role="status"></span>
</footer>
<script>
const $ = id => document.getElementById(id);
const send = body => fetch('/choose', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                       body: JSON.stringify(body)});
let stopped = false;
function end(text) {
  stopped = true;
  $('note').textContent = text;
  $('numbers').textContent = '';
  for (const el of document.querySelectorAll('input, select, button')) el.disabled = true;
}
$('view').onchange = e => send({view: e.target.value});
$('preset').onchange = e => send({preset: e.target.value});
$('stop').onclick = async () => { await fetch('/stop', {method: 'POST'}); end('Stopped. You can close this page.'); };
async function refresh() {
  if (stopped) return;
  try {
    const s = await (await fetch('/stats')).json();
    if (s.error) return end(s.error);
    $('view').querySelector(`[value=${s.view}]`).checked = true;
    if (document.activeElement !== $('preset')) $('preset').value = s.preset;
    $('note').textContent = s.summary;
    if (s.frames) $('numbers').textContent =
      `${s.fps.toFixed(0)} of ${s.source_fps.toFixed(0)} frames per second, ${s.delay_ms.toFixed(0)} ms delay, ` +
      `${s.width}\\u00d7${s.height}`;
  } catch { return end('The program has stopped. You can close this page.'); }
  setTimeout(refresh, 1000);
}
refresh();
</script>
</body>
</html>
"""


class LiveServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, session: LiveSession, port: int) -> None:
        super().__init__(("127.0.0.1", port), LiveHandler)
        self.session = session
        self.port = int(self.server_address[1])


class LiveHandler(BaseHTTPRequestHandler):
    server: LiveServer

    def _allowed(self) -> bool:
        """Only this page may see the camera: refuse other sites open in the same browser."""
        hosts = {f"127.0.0.1:{self.server.port}", f"localhost:{self.server.port}"}
        same_site = self.headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none")
        origin = self.headers.get("Origin")
        return (self.headers.get("Host") in hosts and same_site
                and (origin is None or origin.removeprefix("http://") in hosts))

    def _reply(self, status: int, body: bytes = b"", kind: str = "text/plain; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._allowed():
            self._reply(403)
        elif self.path == "/":
            self._reply(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/stats":
            self._reply(200, json.dumps(self.server.session.stats()).encode(), "application/json")
        elif self.path == "/stream":
            self._stream()
        else:
            self._reply(404)

    def do_POST(self) -> None:
        if not self._allowed():
            self._reply(403)
        elif self.path == "/stop":
            self._reply(204)
            threading.Thread(target=self.server.shutdown, daemon=True).start()
        elif self.path == "/choose":
            try:
                length = int(self.headers.get("Content-Length", 0))
                wanted = json.loads(self.rfile.read(min(length, 1000)))
                self.server.session.choose(preset=wanted.get("preset"), view=wanted.get("view"))
            except (ValueError, TypeError, AttributeError):
                self._reply(400)
            else:
                self._reply(204)
        else:
            self._reply(404)

    def _stream(self) -> None:
        """Motion JPEG: one endless reply holding picture after picture."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        number = 0
        try:
            while self.server.session.running:
                item = self.server.session.next_jpeg(number)
                if item is None:
                    continue
                number, jpeg = item
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg))
                self.wfile.write(jpeg + b"\r\n")
        except OSError:
            pass  # the browser tab was closed

    def log_message(self, format: str, *args: Any) -> None:
        """Stay quiet: one line per request would hide the useful output."""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Enhance a webcam or a playing video in real time.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--source", default="0", help="camera number, or a video file to play in a loop")
    source.add_argument("--demo", choices=list(DEMOS), help="play a generated demo clip")
    p.add_argument("--preset", choices=["auto", *PRESETS], default="auto")
    p.add_argument("--max-height", type=int, choices=SIZES, default=720,
                   help="largest working size; it drops by itself when the computer cannot keep up")
    p.add_argument("--port", type=int, default=8600)
    p.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        try:
            if args.demo:
                print("Drawing the demo clip, about half a minute…", flush=True)
                source = LiveSource.file(write_demo(args.demo, Path(folder) / "demo.mp4"))
            elif args.source.isdigit():
                source = LiveSource.camera(int(args.source))
            else:
                source = LiveSource.file(args.source)
            session = LiveSession(source, args.preset, largest=args.max_height)
            server = LiveServer(session, args.port)
        except (VideoError, OSError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        session.start()
        address = f"http://127.0.0.1:{server.port}"
        print(f"Live at {address}  (press Ctrl+C or the Stop button to end)", flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stats = session.stats()
            session.stop()
            server.server_close()
        print(f"Stopped. {stats['frames']} frames shown, {stats['skipped']} skipped, {stats['fps']} fps, "
              f"{stats['delay_ms']} ms delay.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
