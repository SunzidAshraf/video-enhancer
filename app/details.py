"""The optional "what each step did" section: steps, scopes and timeline."""
from __future__ import annotations

from typing import Any

import charts
import cv2
import numpy as np
import streamlit as st

from video_enhancer import EnhancerConfig, VideoResult
from video_enhancer import diagnostics as diag

DENOISE_LABELS = {"bilateral": "Bilateral (grain, fast)", "amf": "Adaptive median (specks)",
                  "nlm": "Non-local means (heavy grain, very slow)", "median": "Median (simple)", "none": "Off"}
RAMP = '<div class="ramp">0 levels <i></i> {} or more</div>'


def _rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _plot(target: Any, figure: Any, alt: str) -> None:
    target.plotly_chart(figure, theme=None, config={"displayModeBar": False}, alt=alt)


def steps(frame: dict[str, Any], cfg: EnhancerConfig) -> None:
    stages, ms = frame["stages"], frame["timings"]
    mode = st.segmented_control("Show", ["Picture", "What changed"], default="Picture", required=True)
    notes = {
        "Original": "As opened",
        "Denoised": f"{DENOISE_LABELS[cfg.denoise].split(' (')[0]}, {ms['denoise']:.1f} ms",
        "Exposure": f"Gamma {frame['gamma']:.2f}, {ms['exposure']:.1f} ms",
        "Local contrast": f"CLAHE limit {cfg.clahe_clip:g}, {ms['contrast']:.1f} ms" if cfg.clahe else "Off",
        "Sharpened": f"Amount {cfg.sharpen_amount:g}, {ms['sharpen']:.1f} ms" if cfg.sharpen_amount else "Off",
        "Final mix": f"Strength {cfg.strength:.0%}, {ms['mix_color_out']:.1f} ms"}
    names = list(stages)
    for row in range(0, len(names), 3):
        for column, i in zip(st.columns(3), range(row, row + 3), strict=True):
            image = stages[names[i]]
            if mode != "Picture":
                image = diag.heatmap(diag.difference_map(stages[names[max(i - 1, 0)]], image), 32)
            column.image(_rgb(image), width="stretch", caption=f"**{names[i]}**: {notes[names[i]]}")
    if mode != "Picture":
        st.html(RAMP.format(32))
        st.caption("Each picture shows the change from the step before it. The scale is fixed, "
                   "so a faint change looks faint.")


def scopes(frame: dict[str, Any]) -> None:
    source, final = frame["stages"]["Original"], frame["stages"]["Final mix"]
    left, right = st.columns(2)
    _plot(left, charts.histogram(diag.luma_histogram(source), diag.luma_histogram(final)),
          "Brightness histograms of the picture before and after")
    freq, before = diag.radial_profile(source)
    _plot(right, charts.radial(freq, before, diag.radial_profile(final)[1]), "Detail by spatial frequency")
    pair = diag.spectrum_pair(source, final)
    for column, image, name in zip(st.columns(2), pair, ("Before", "After"), strict=True):
        column.image(_rgb(image), width=420, caption=f"**2D spectrum, {name.lower()}**: "
                     "slow changes at the centre, fine detail and noise at the edges")


def timeline(result: VideoResult) -> None:
    rec = result.records
    t, cuts = [r.time_s for r in rec], [r.time_s for r in rec if r.scene_cut]
    _plot(st, charts.luminance(t, [r.luma_source for r in rec], [r.luma_enhanced for r in rec], cuts),
          "Average brightness over time")
    left, right = st.columns(2)
    _plot(left, charts.exposure(t, [r.gamma for r in rec], cuts), "Gamma over time")
    _plot(right, charts.deflicker(t, [r.gain for r in rec], cuts), "Flicker correction over time")
    left, right = st.columns(2)
    sampled = [(r.time_s, r.ssim_to_source) for r in rec if r.ssim_to_source is not None]
    _plot(left, charts.similarity([s[0] for s in sampled], [s[1] for s in sampled]), "Similarity to the original")
    left.caption("This shows how much changed, not how good it looks. Doing nothing would score 1.")
    _plot(right, charts.latency(result.stage_means()), "Average time per step")
    s = result.summary()
    st.caption(f"{s['frames']} frames at {s['width']} x {s['height']}, {s['render_fps']:.1f} frames per second. "
               f"Flicker went from {s['flicker_source']:.1f}% to {s['flicker_enhanced']:.1f}%.")
    csv_path = result.enhanced.with_suffix(".csv")
    if not csv_path.exists():
        result.write_csv(csv_path)
    one, two = st.columns(2)
    one.download_button("Download measurements (CSV)", csv_path.read_bytes(), "metrics.csv", "text/csv",
                        width="stretch", on_click="ignore")
    two.download_button("Download measurements (JSON)", result.to_json(), "metrics.json", "application/json",
                        width="stretch", on_click="ignore")
