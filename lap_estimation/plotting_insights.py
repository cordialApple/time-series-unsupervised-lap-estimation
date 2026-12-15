from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import LineCollection

from .insights import TRIP_CURRENT_A, ZONE_DEFICIT_BAR
from .plotting_physics import BLUE, INK, MUTED, ORANGE, _panel_title, _save, _style


def _title(ax, text):
    ax.set_title(text, loc="left", fontweight="bold", fontsize=10.5, pad=9)


def _legend_below(ax):
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)


def _label(ax, text, position, color=INK, **kwargs):
    ax.annotate(text, position, color=color, fontsize=9, fontweight="bold", **kwargs)


def _braking_event(ax, oil):
    window = np.array(oil["window_s"])
    for run in oil["measured_by_run"]:
        ax.plot(window, run, color=BLUE, alpha=0.25, linewidth=1.0)
    expected = np.mean(oil["expected_by_run"], axis=0)
    ax.plot(window, expected, color=MUTED, linewidth=2.2, linestyle="--", label="expected from RPM and oil temperature")
    ax.plot(window, np.mean(oil["measured_by_run"], axis=0), color=BLUE, linewidth=2.6, label="measured")
    ax.axvline(0, color=MUTED, linewidth=0.8, linestyle=":")
    _label(ax, f"{oil['lowest_bar']:.1f} bar", (oil["lowest_at_s"], oil["lowest_bar"]), BLUE, xytext=(14, -16), textcoords="offset points")
    ax.set(xlabel="Time from braking past 0.4 g (s)", ylabel="Oil pressure (bar)", ylim=(0, None))
    _legend_below(ax)


def _oil_map(fig, ax, places):
    points = np.column_stack([places["path_x"], places["path_y"]])
    turn = -np.angle(complex(*(points[-1] - points[0])))
    points = points @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    loss = np.clip(places["mean_deficit"], 0, None)
    trace = LineCollection(np.stack([points[:-1], points[1:]], axis=1), array=loss[:-1], cmap=sns.light_palette(ORANGE, as_cmap=True), linewidths=6, capstyle="round")
    trace.set_clim(0, 1.5 * ZONE_DEFICIT_BAR)
    ax.plot(*points.T, color=MUTED, linewidth=7.5, solid_capstyle="round")
    ax.add_collection(trace)
    trace.set_zorder(3)
    ax.plot(*points[0], "o", color=INK, markersize=8, zorder=4)
    ax.plot(*points[-1], "s", color=INK, markersize=7, zorder=4)
    _label(ax, "start", points[0], xytext=(10, 4), textcoords="offset points")
    _label(ax, "last corner", points[-1], xytext=(10, 4), textcoords="offset points")
    ax.set_aspect("equal")
    ax.margins(0.08)
    ax.set(xlabel="Metres (approximate, may be mirrored)", ylabel="Metres")
    bar = fig.colorbar(trace, ax=ax, shrink=0.75, pad=0.02, extend="max")
    bar.set_label("Pressure below expected (bar)")
    bar.outline.set_visible(False)


def render_oil_pressure(insights, output_path):
    with _style(), sns.plotting_context("paper", font_scale=1.1):
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.0, 1.15]})
        _braking_event(axes[0], insights["oil_braking"])
        _panel_title(axes[0], "a", f"Pressure collapses in braking ({insights['oil_braking']['events']} events, thin lines = runs)")
        _oil_map(fig, axes[1], insights["oil_places"])
        _panel_title(axes[1], "b", "Same places lose pressure run after run")
        sns.despine(fig)
    return _save(fig, output_path)


def render_coasting(insights, output_path):
    coasting = insights["coasting"]
    points = pd.DataFrame({"coasting": np.ravel(coasting["coasting_points"]), "lost": np.ravel(coasting["lost_pct"])})
    with _style(), sns.plotting_context("paper", font_scale=1.1):
        fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        for x, y in zip(coasting["coasting_points"], coasting["lost_pct"]):
            ends = np.array([min(x), max(x)])
            ax.plot(ends, np.polyval(np.polyfit(x, y, 1), ends), color=BLUE, alpha=0.35, linewidth=1.2)
        sns.scatterplot(data=points, x="coasting", y="lost", color=BLUE, s=34, edgecolor="white", linewidth=0.8, ax=ax)
        ax.set(xlabel="Extra coasting versus run's own norm (points)", ylabel="Extra sector time versus run's own pace (%)")
        _label(ax, "one line per run, one dot per sector", (0.02, 0.95), BLUE, xycoords="axes fraction")
        _title(ax, "Runs lose time in sectors where they coast more")
        sns.despine(fig)
    return _save(fig, output_path)


def render_battery_dips(insights, output_path):
    dips = insights["battery_dips"]
    with _style(), sns.plotting_context("paper", font_scale=1.1):
        fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
        for trace in dips["trace_by_run"]:
            ax.plot(dips["window_s"], trace, color=BLUE, alpha=0.3, linewidth=1.1)
        ax.plot(dips["window_s"], np.mean(dips["trace_by_run"], axis=0), color=BLUE, linewidth=2.6)
        ax.axvline(0, color=MUTED, linewidth=1.0, linestyle=":")
        _label(ax, "button pressed", (0, ax.get_ylim()[0]), MUTED, xytext=(-6, 6), textcoords="offset points", ha="right")
        ax.set(xlabel="Time from button press (s)", ylabel="Battery voltage change (V)")
        _title(ax, "Every in-run voltage dip sits on a shift-button press (thin lines = runs)")
        sns.despine(fig)
    return _save(fig, output_path)


def render_fault_trips(insights, output_path):
    pulls = pd.DataFrame(insights["fault_trips"]["pulls"])
    order = {session: row for row, session in enumerate(sorted(pulls["session"].unique()))}
    jitter = np.random.default_rng(0).uniform(-0.22, 0.22, len(pulls))
    rows = pulls["session"].map(order) + jitter
    tripped = pulls["tripped"].astype(bool)
    with _style(), sns.plotting_context("paper", font_scale=1.1):
        fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
        ax.axvline(TRIP_CURRENT_A, color=MUTED, linewidth=1.0, linestyle="--")
        ax.scatter(pulls["peak_a"][~tripped], rows[~tripped], s=34, color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.6, label="no trip")
        ax.scatter(pulls["peak_a"][tripped], rows[tripped], s=70, color=ORANGE, marker="X", edgecolor="white", linewidth=0.8, label="fault 4 trip", zorder=3)
        ax.set_yticks(list(order.values()), [f"session {session + 1}" for session in order])
        ax.invert_yaxis()
        ax.set(xlabel="Peak motor current in pull (A AC)")
        _legend_below(ax)
        _title(ax, f"Fault 4 appears only in pulls that reach about {TRIP_CURRENT_A} A")
        sns.despine(fig)
    return _save(fig, output_path)


def render_insight_figures(insights, figure_root):
    figure_root = Path(figure_root)
    return [
        render_oil_pressure(insights, figure_root / "insight-oil-pressure.png"),
        render_coasting(insights, figure_root / "insight-coasting.png"),
        render_battery_dips(insights, figure_root / "insight-battery-dips.png"),
        render_fault_trips(insights, figure_root / "insight-fault-trips.png"),
    ]
