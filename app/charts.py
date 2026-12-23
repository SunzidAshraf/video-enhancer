"""Plotly figures. Amber is always the original and blue is always the result."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np
import plotly.graph_objects as go
from viewer import ENHANCED, SOURCE

Values: TypeAlias = np.ndarray | Sequence[float]
TEXT, MUTED, GRID, NEUTRAL = "#ededed", "#b5b5b5", "#3a3a3a", "#a6a6a6"
STAGE_LABELS = {"denoise": "Denoise", "color_in": "BGR to LAB", "exposure": "Exposure",
                "contrast": "Local contrast", "sharpen": "Sharpen", "mix_color_out": "Mix and LAB to BGR"}


def _layout(fig: go.Figure, title: str, x: str, y: str, height: int = 270) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=TEXT), x=0, xanchor="left", y=0.97),
        height=height, margin=dict(l=8, r=16, t=64, b=8), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
        font=dict(color=MUTED, size=13, family="Archivo, 'Source Sans', sans-serif"),
        hoverlabel=dict(bgcolor="#333", bordercolor="#555", font=dict(color=TEXT)),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom", font=dict(color=TEXT)))
    fig.update_xaxes(title=x, showgrid=False, zeroline=False, linecolor=GRID, automargin=True)
    fig.update_yaxes(title=y, gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def _line(x: Values, y: Values, name: str, color: str, **kwargs: Any) -> go.Scatter:
    return go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=2), **kwargs)


def histogram(source: np.ndarray, enhanced: np.ndarray) -> go.Figure:
    fig, levels = go.Figure(), np.arange(256)
    for values, name, color, fill in ((source, "Before", SOURCE, "rgba(212,138,42,.18)"),
                                      (enhanced, "After", ENHANCED, "rgba(79,155,224,.18)")):
        fig.add_trace(_line(levels, values, name, color, fill="tozeroy", fillcolor=fill,
                            hovertemplate="%{y:.2f}%"))
    _layout(fig, "Luminance histogram", "L level", "% of pixels", 330)
    # One huge bin (pure black, flat sky) should not flatten everything else.
    top = max(np.percentile(source, 99), np.percentile(enhanced, 99)) * 1.35
    return fig.update_yaxes(range=[0, max(float(top), 0.2)])


def radial(freq: np.ndarray, source: np.ndarray, enhanced: np.ndarray) -> go.Figure:
    fig = go.Figure([_line(freq, source, "Before", SOURCE, hovertemplate="%{y:.2f}"),
                     _line(freq, enhanced, "After", ENHANCED, hovertemplate="%{y:.2f}")])
    return _layout(fig, "Detail by spatial frequency", "Cycles per pixel (finer detail to the right)",
                   "log10 magnitude", 330)


def _mark_cuts(fig: go.Figure, cuts: list[float]) -> go.Figure:
    for t in cuts[:30]:
        fig.add_vline(x=t, line=dict(color=MUTED, width=1.5, dash="6px,4px"))
    if cuts:
        fig.add_annotation(x=cuts[0], y=1, yref="paper", text="Scene cut", showarrow=False,
                           xanchor="left", xshift=4, font=dict(color=MUTED, size=12))
    return fig


def luminance(t: Values, source: Values, enhanced: Values, cuts: list[float]) -> go.Figure:
    fig = go.Figure([_line(t, source, "Before", SOURCE, hovertemplate="%{y:.1f}"),
                     _line(t, enhanced, "After", ENHANCED, hovertemplate="%{y:.1f}")])
    return _mark_cuts(_layout(fig, "Average luminance", "Seconds", "L level"), cuts)


def exposure(t: Values, gamma: Values, cuts: list[float]) -> go.Figure:
    fig = go.Figure(_line(t, gamma, "Gamma", NEUTRAL, hovertemplate="%{y:.3f}"))
    _layout(fig, "Gamma applied (above 1 brightens)", "Seconds", "Gamma", 230)
    return _mark_cuts(_floor_range(fig, gamma, 0.1), cuts)


def deflicker(t: Values, gain: Values, cuts: list[float]) -> go.Figure:
    percent = 100 * (np.asarray(gain) - 1)
    fig = go.Figure(_line(t, percent, "Correction", NEUTRAL, hovertemplate="%{y:+.1f}%"))
    _layout(fig, "Flicker correction", "Seconds", "% brightness", 230)
    return _mark_cuts(_floor_range(fig, percent, 2.0), cuts)


def similarity(t: Values, values: Values) -> go.Figure:
    fig = go.Figure(_line(t, values, "SSIM", ENHANCED, hovertemplate="%{y:.3f}"))
    _layout(fig, "Similarity to the original (SSIM)", "Seconds", "SSIM", 230)
    return _floor_range(fig, values, 0.05)


def _floor_range(fig: go.Figure, values: Values, minimum: float) -> go.Figure:
    """Stop the axis from zooming until meaningless jitter looks dramatic."""
    lo, hi = float(np.min(values)), float(np.max(values))
    mid, half = (lo + hi) / 2, max((hi - lo) * 0.6, minimum)
    return fig.update_yaxes(range=[mid - half, mid + half])


def latency(stage_ms: dict[str, float]) -> go.Figure:
    names = [STAGE_LABELS[k] for k in stage_ms][::-1]
    values = list(stage_ms.values())[::-1]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker=dict(color=NEUTRAL, cornerradius=4),
                           width=0.55, text=[f"{v:.1f}" for v in values], textposition="outside",
                           textfont=dict(color=TEXT), cliponaxis=False, hovertemplate="%{x:.2f} ms<extra></extra>"))
    _layout(fig, f"Time per stage: {sum(values):.1f} ms per frame", "Milliseconds", "", 300)
    return (fig.update_layout(hovermode="closest").update_yaxes(showgrid=False)
            .update_xaxes(range=[0, max(values) * 1.15], showgrid=True, gridcolor=GRID))
