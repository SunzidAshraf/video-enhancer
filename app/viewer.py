"""Self-contained HTML viewers: a still curtain-wipe and a synchronised video pair.

Only numbers and base64 data are ever interpolated into the markup, never file
names or other user-supplied text.
"""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np

SOURCE, ENHANCED = "#d48a2a", "#4f9be0"

_STYLE = """
<style>
  * { box-sizing: border-box; margin: 0; }
  /* A visible scrollbar narrows the picture, and the frame then fits itself to the wrong height. */
  html { scrollbar-width: none; }
  body { background: #1e1e1e; color: #ededed; font: 500 14px/1.4 Archivo, "Segoe UI", system-ui, sans-serif; }
  .stage { position: relative; width: 100%%; max-width: %(max_w)dpx; margin: 0 auto; aspect-ratio: %(w)d / %(h)d;
           background: #141414; overflow: hidden; --x: 50%%; }
  .stage > .layer { position: absolute; inset: 0; width: 100%%; height: 100%%; object-fit: contain; display: block; }
  .stage > .source { clip-path: inset(0 calc(100%% - var(--x)) 0 0); }
  .edge { position: absolute; top: 0; bottom: 0; left: var(--x); width: 2px; margin-left: -1px; background: #fff; pointer-events: none; }
  .edge::after { content: ""; position: absolute; top: 50%%; left: 50%%; width: 36px; height: 36px; margin: -18px; border-radius: 50%%;
                 background: #fff url("data:image/svg+xml,%%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 36 36' fill='none' stroke='%%231e1e1e' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'%%3E%%3Cpath d='M14 12l-6 6 6 6M22 12l6 6-6 6'/%%3E%%3C/svg%%3E"); }
  .wipe { position: absolute; inset: 0; width: 100%%; height: 100%%; opacity: 0; cursor: ew-resize; touch-action: pan-y; }
  .wipe:focus-visible ~ .edge { width: 4px; margin-left: -2px; background: #4f9be0; }
  .tag { position: absolute; top: 12px; padding: 4px 10px; background: rgba(20,20,20,.82); border-radius: 3px; pointer-events: none; }
  .tag.s { left: 12px; border-left: 4px solid %(source)s; }
  .tag.e { right: 12px; border-right: 4px solid %(enhanced)s; }
</style>"""


def _style(width: int, height: int) -> str:
    # Keep the whole picture on screen, also when it is square or upright.
    max_w = min(1600, round(640 * width / height))
    return _STYLE % {"w": width, "h": height, "max_w": max_w, "source": SOURCE, "enhanced": ENHANCED}


def _jpeg(image: np.ndarray, max_side: int = 1600) -> str:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise ValueError("could not encode the preview image")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def wipe_html(source: np.ndarray, enhanced: np.ndarray) -> str:
    """Before/after still with a draggable, keyboard-accessible divider."""
    h, w = source.shape[:2]
    return f"""{_style(w, h)}
<div class="stage" id="stage">
  <img class="layer" src="{_jpeg(enhanced)}" alt="Enhanced frame">
  <img class="layer source" src="{_jpeg(source)}" alt="Source frame">
  <input class="wipe" id="wipe" type="range" min="0" max="100" step="0.1" value="50" aria-label="Position of the divider between before and after">
  <div class="edge"></div><span class="tag s">Before</span><span class="tag e">After</span>
</div>
<script>
  const stage = document.getElementById("stage");
  document.getElementById("wipe").addEventListener("input", e => stage.style.setProperty("--x", e.target.value + "%"));
</script>"""


def player_html(source: Path, enhanced: Path, width: int, height: int, fps: float, has_audio: bool) -> str:
    """Two clips locked to one transport, shown as a wipe or side by side."""
    src, enh = (base64.b64encode(p.read_bytes()).decode() for p in (source, enhanced))
    sound = '<button id="sound" type="button" aria-pressed="false">Sound off</button>' if has_audio else ""
    return _style(width, height) + """
<style>
  .stage.side { aspect-ratio: %d / %d; max-width: 1800px; }
  .stage.side > .layer { width: calc(50%% - 2px); }
  .stage.side > .source { clip-path: none; }
  .stage.side > .enhanced { left: auto; right: 0; }
  .stage.side .edge, .stage.side .wipe { display: none; }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 0 4px; }
  button { font: inherit; color: #ededed; background: #333; border: 1px solid #555; border-radius: 4px; padding: 6px 14px; min-height: 36px; cursor: pointer; }
  button:hover { background: #3f3f3f; }
  button:focus-visible, #seek:focus-visible { outline: 2px solid #4f9be0; outline-offset: 2px; }
  button:disabled { opacity: .5; cursor: default; }
  #play { min-width: 76px; background: #ededed; color: #1e1e1e; border-color: #ededed; }
  #seek { flex: 1 1 180px; accent-color: #ededed; }
  #time { font-variant-numeric: tabular-nums; color: #bdbdbd; min-width: 92px; text-align: right; }
</style>
<div class="stage" id="stage">
  <video class="layer enhanced" id="enh" playsinline loop muted></video>
  <video class="layer source" id="src" playsinline muted></video>
  <input class="wipe" id="wipe" type="range" min="0" max="100" step="0.1" value="50" aria-label="Position of the divider between before and after">
  <div class="edge"></div><span class="tag s">Before</span><span class="tag e">After</span>
</div>
<div class="bar">
  <button id="play" type="button" disabled>Play</button>
  <input id="seek" type="range" min="0" max="1000" value="0" aria-label="Playback position">
  <span id="time">0.0 / 0.0 s</span>
  <button id="mode" type="button">Side by side</button>%s
</div>
<script>
(() => {
  const $ = id => document.getElementById(id), frame = 1 / %f;
  const stage = $("stage"), lead = $("enh"), follow = $("src"), play = $("play"), seek = $("seek");
  const url = b64 => URL.createObjectURL(new Blob([Uint8Array.from(atob(b64), c => c.charCodeAt(0))], {type: "video/mp4"}));
  let ready = 0;
  for (const v of [lead, follow]) v.addEventListener("canplay", () => { if (++ready === 2) play.disabled = false; }, {once: true});
  lead.src = url("%s"); follow.src = url("%s");

  const show = () => {
    if (!lead.duration) return;
    if (document.activeElement !== seek || !lead.paused) seek.value = 1000 * lead.currentTime / lead.duration;
    $("time").textContent = lead.currentTime.toFixed(1) + " / " + lead.duration.toFixed(1) + " s";
  };
  // The enhanced clip leads; the source is nudged back whenever it drifts by more than a frame.
  const tick = () => {
    const drift = follow.currentTime - lead.currentTime;
    if (Math.abs(drift) > 8 * frame) follow.currentTime = lead.currentTime;
    else if (Math.abs(drift) > frame) follow.playbackRate = drift > 0 ? 0.92 : 1.08;
    else follow.playbackRate = 1;
    if (follow.paused && !follow.ended) follow.play().catch(() => {});
    show();
    if (!lead.paused) requestAnimationFrame(tick);
  };
  lead.addEventListener("play", () => { play.textContent = "Pause"; follow.currentTime = lead.currentTime; follow.play().catch(() => {}); tick(); });
  lead.addEventListener("pause", () => { play.textContent = "Play"; follow.pause(); follow.currentTime = lead.currentTime; });
  lead.addEventListener("seeked", () => { if (lead.paused || lead.currentTime < frame) follow.currentTime = lead.currentTime; show(); });
  lead.addEventListener("loadedmetadata", show);
  play.addEventListener("click", () => lead.paused ? lead.play() : lead.pause());
  seek.addEventListener("input", () => { lead.currentTime = seek.value / 1000 * lead.duration; });
  $("wipe").addEventListener("input", e => stage.style.setProperty("--x", e.target.value + "%%"));
  $("mode").addEventListener("click", e => { e.target.textContent = stage.classList.toggle("side") ? "Wipe" : "Side by side"; });
  if ($("sound")) $("sound").addEventListener("click", e => {
    lead.muted = !lead.muted;
    e.target.textContent = lead.muted ? "Sound off" : "Sound on";
    e.target.setAttribute("aria-pressed", String(!lead.muted));
  });
})();
</script>""" % (width * 2 + 8, height, sound, fps, enh, src)
