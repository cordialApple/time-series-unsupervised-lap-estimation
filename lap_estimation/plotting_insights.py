from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import LineCollection

from .insights import PLACE_STEP_M, TRIP_CURRENT_A, ZONE_DEFICIT_BAR
from .plotting_physics import BLUE, INK, MUTED, ORANGE, _panel_title, _save, _style


def _title(ax, text):
    ax.set_title(text, loc="left", fontweight="bold", fontsize=10.5, pad=9)


def _legend_below(ax):
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)


def _label(ax, text, position, color=INK, **kwargs):
    ax.annotate(text, position, color=color, fontsize=9, fontweight="bold", **kwargs)


def render_oil_braking(insights, output_path):
    oil = insights["oil_braking"]
    window = np.array(oil["window_s"])
    measured, expected = np.mean(oil["measured_by_run"], axis=0), np.mean(oil["expected_by_run"], axis=0)
    with _style(), sns.plotting_context("paper", font_scale=1.1):
        fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        ax.fill_between(window, measured, expected, where=(window >= 0) & (measured < expected), interpolate=True, color=ORANGE, alpha=0.18, linewidth=0)
        for run in oil["measured_by_run"]:
            ax.plot(window, run, color=BLUE, alpha=0.25, linewidth=1.0)
        ax.plot(window, expected, color=MUTED, linewidth=2.2, linestyle="--", label="expected from RPM and oil temperature")
        ax.plot(window, measured, color=BLUE, linewidth=2.8, label="measured")
        ax.axvline(0, color=MUTED, linewidth=0.8, linestyle=":")
        _label(ax, "brakes bite", (0, 0.12), MUTED, xytext=(-6, 0), textcoords="offset points", ha="right")
        _label(ax, f"{oil['lowest_bar']:.1f} bar, {oil['expected_bar']:.1f} expected", (oil["lowest_at_s"], oil["lowest_bar"]), BLUE, xytext=(8, -20), textcoords="offset points")
        ax.set(xlabel="Time from braking past 0.4 g (s)", ylabel="Oil pressure (bar)", ylim=(0, None), xlim=(window[0], window[-1]))
        _legend_below(ax)
        _title(ax, f"Oil pressure collapses in braking ({oil['events']} stops, thin lines = {len(oil['measured_by_run'])} runs)")
        sns.despine(fig)
    return _save(fig, output_path)


def render_oil_map(insights, output_path):
    places = insights["oil_places"]
    points = np.column_stack([places["path_x"], places["path_y"]])
    turn = -np.angle(complex(*(points[-1] - points[0])))
    points = points @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    loss = np.clip(places["mean_deficit"], 0, None)
    middle = points.mean(axis=0)
    with _style(), sns.plotting_context("paper", font_scale=1.1):
        fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)
        ax.plot(*points.T, color=MUTED, linewidth=10.5, solid_capstyle="round")
        trace = LineCollection(np.stack([points[:-1], points[1:]], axis=1), array=loss[:-1], cmap=sns.light_palette(ORANGE, as_cmap=True), linewidths=8.5, capstyle="round", zorder=3)
        trace.set_clim(0, 1.5 * ZONE_DEFICIT_BAR)
        ax.add_collection(trace)
        for number, zone in enumerate(places["zones"], start=1):
            center = round((zone["start_m"] + zone["end_m"]) / 2 / PLACE_STEP_M)
            along = points[min(center + 3, len(points) - 1)] - points[max(center - 3, 0)]
            outward = np.array([-along[1], along[0]]) / np.linalg.norm(along)
            outward *= np.sign(outward @ (points[center] - middle)) or 1
            _label(ax, str(number), points[center], xytext=15 * outward, textcoords="offset points", ha="center", va="center")
        for marker, text, point in (("o", "start", points[0]), ("s", "last corner", points[-1])):
            ax.plot(*point, marker, color=INK, markersize=8, zorder=4)
            _label(ax, text, point, MUTED, xytext=(12, 4), textcoords="offset points")
        left, bottom = points.min(axis=0)
        ax.plot([left, left + 50], [bottom - 22] * 2, color=INK, linewidth=2)
        _label(ax, "about 50 m", (left + 25, bottom - 22), MUTED, xytext=(0, -13), textcoords="offset points", ha="center")
        ax.set_aspect("equal")
        ax.margins(0.08)
        ax.axis("off")
        bar = fig.colorbar(trace, ax=ax, shrink=0.6, pad=0.02, extend="max")
        bar.set_label("Pressure below expected (bar)")
        bar.outline.set_visible(False)
        _title(ax, f"{len(places['zones'])} zones, {places['zone_course_share']:.0%} of course, hold {places['zone_loss_share']:.0%} of oil pressure loss")
    return _save(fig, output_path)


def render_oil_missed(insights, output_path):
    by_recording = insights["cornering_claim"]["by_recording"]
    panels = (
        ("raw_lateral", 'Raw logger "lateral"', "Old evidence: flat at same rpm"),
        ("cornering", "Corrected cornering", "Cornering: flat too"),
        ("braking", "Corrected braking", "Braking: jumps when oil is low"),
    )
    with _style(), sns.plotting_context("paper", font_scale=1.1):
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.0), sharey=True, constrained_layout=True)
        for letter, ax, (channel, label, title) in zip("abc", axes, panels):
            groups = [by_recording[group][channel] for group in ("whole_session", "same_rpm", "low_oil")]
            averages = np.mean(groups, axis=1)
            ax.plot(range(3), groups, color=BLUE, alpha=0.3, linewidth=1.0)
            ax.plot(range(3), averages, color=BLUE, linewidth=2.6, marker="o", markersize=7)
            for x, (values, average) in enumerate(zip(groups, averages)):
                _label(ax, f"{average:.2f}", (x, max(values)), xytext=(0, 7), textcoords="offset points", ha="center")
            ax.set_xticks(range(3), ["whole\nsession", "8,000+ rpm\noil normal", "8,000+ rpm\noil low"])
            ax.set(xlabel=label, xlim=(-0.4, 2.4), ylim=(0, 1.6))
            _panel_title(ax, letter, title)
        axes[0].set_ylabel("Mean of 1-second peaks (g)")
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
        render_oil_braking(insights, figure_root / "insight-oil-braking.png"),
        render_oil_map(insights, figure_root / "insight-oil-map.png"),
        render_oil_missed(insights, figure_root / "insight-oil-missed.png"),
        render_coasting(insights, figure_root / "insight-coasting.png"),
        render_battery_dips(insights, figure_root / "insight-battery-dips.png"),
        render_fault_trips(insights, figure_root / "insight-fault-trips.png"),
    ]
