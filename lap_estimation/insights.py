from dataclasses import dataclass
from itertools import permutations, product

import numpy as np
import pandas as pd
import scipy.sparse as sparse
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve
from sklearn.preprocessing import SplineTransformer

from .data import discover_csvs, file_sha256, load_recording
from .datasets import resolve_dataset
from .physics import benjamini_hochberg, segment_runs


AIM_HZ = 20
EV_HZ = 10
GRAVITY = 9.80665
COASTING_THROTTLE_PCT = 10
COASTING_BRAKE_BAR = 2
SECTORS = 10
PLACE_STEP_M = 2.0
ZONE_DEFICIT_BAR = 1.0
PRESS_LEVEL = 2500
DIP_VOLTS = 0.7
FAULT_CODE = 4
HARD_PULL_A = 200
TRIP_CURRENT_A = 300
LOADS = ("braking", "cornering", "accelerating")
BRAKE_ON_BAR = 2
DASHBOARD_RPM = 8000
DASHBOARD_DIP_BAR = 1.5
DASHBOARD_RECORDING = 7
OIL_KNOTS = np.array([3000, 5000, 7500, 10000, 13000], dtype=float)[:, None]

AIM_CHANNELS = {
    "inline": "InlineAcc",
    "lateral": "LateralAcc",
    "yaw": "YawRate",
    "rpm": "ECU RPM",
    "throttle": "ECU ThrottlePos",
    "brake": "Rear Brake",
    "oil_pressure": "Oil Pressure",
    "oil_temp": "Oil Temp",
    "lambda": "ECU Lambda1",
    "lambda_target": "ECU TargLambda",
    "fuel_cut": "ECU DecelCutActi",
    "limiter": "ECU EngLimitAct",
    "battery": "ECU BatteryVolt",
    "button_1": "ECU GenericSen1",
    "button_2": "ECU GenericSen2",
}
EV_CHANNELS = {
    "rpm": "Motor RPM [Rpm]",
    "volts": "MC Volts [V]",
    "ac_current": "AC Current",
    "pack_current": "Pack_Current",
    "fault": "Fault Code",
}


@dataclass
class CourseRun:
    id: str
    recording: int
    frame: pd.DataFrame


def sign_flip_p(values):
    values = np.asarray(values, dtype=float)
    signs = np.array(list(product([1, -1], repeat=len(values))))
    return float(np.mean(np.abs(signs @ values) >= abs(values.sum()) * (1 - 1e-12)))


def t_interval(values, level=0.95):
    values = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.5 + level / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean() - half), float(values.mean() + half)


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    stepped = np.maximum.accumulate(p_values[order] * (len(p_values) - np.arange(len(p_values))))
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted


def spans(mask, minimum=1):
    edges = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(mask, dtype=int), [0])))).reshape(-1, 2)
    return [(int(start), int(stop)) for start, stop in edges if stop - start >= minimum]


def _rolling_mean(values, samples, center=False):
    return pd.Series(values).rolling(samples, center=center, min_periods=1).mean().to_numpy()


def _unit_effect(values):
    low, high = t_interval(values)
    return {"mean": float(np.mean(values)), "low": low, "high": high, "p_value": sign_flip_p(values), "per_unit": [float(value) for value in values]}


def _numeric_channels(recording, channels):
    return pd.DataFrame({name: pd.to_numeric(recording[column], errors="coerce") for name, column in channels.items()})


def _load_aim_frames(project_root):
    specification = resolve_dataset("aim_2023", project_root)
    frames = {}
    for path in discover_csvs(specification.raw_root):
        recording = load_recording(path, specification)
        frame = _numeric_channels(recording, AIM_CHANNELS).interpolate(limit_direction="both")
        started = pd.to_datetime(recording.attrs["metadata"]["Time"], format="%I:%M %p")
        frame.attrs["clock_s"] = started.hour * 3600 + started.minute * 60
        frames[int(path.stem)] = frame
    return frames


def _level_accelerometer(frames, segments):
    rest = []
    for frame in frames.values():
        spread = frame[["inline", "lateral", "yaw"]].rolling(41, center=True).std()
        still = (spread["inline"] < 0.02) & (spread["lateral"] < 0.02) & (spread["yaw"] < 0.6)
        if still.sum() > 40:
            rest.append(frame.loc[still, ["inline", "lateral"]].median().to_numpy())
    zero = np.median(rest, axis=0)
    candidates = np.radians(np.arange(0, 90, 0.5))
    mounts = []
    for number, start, stop in segments:
        part = frames[number].iloc[start:stop]
        horizontal = part[["inline", "lateral"]].to_numpy() - zero
        coupling = [abs(np.corrcoef(horizontal @ [np.cos(angle), np.sin(angle)], part["yaw"])[0, 1]) for angle in candidates]
        mounts.append(candidates[int(np.argmin(coupling))])
    mount = float(np.median(mounts))
    for frame in frames.values():
        horizontal = frame[["inline", "lateral"]].to_numpy() - zero
        # Logger sits turned about vertical, so raw InlineAcc mixes braking with cornering.
        frame["long_g"] = -horizontal @ [np.cos(mount), np.sin(mount)]
        frame["lat_g"] = horizontal @ [np.sin(mount), -np.cos(mount)]
        frame["brake"] -= np.percentile(frame["brake"], 10)
    return np.degrees(mount)


def _launch_sample(long_g, start):
    smooth = _rolling_mean(long_g, 5, center=True)
    first = max(0, start - 80)
    pull = first + int(np.flatnonzero(smooth[first : start + 40] > 0.3)[0])
    quiet = np.flatnonzero(smooth[first:pull] < 0.1)
    return first + int(quiet[-1]) + 1 if len(quiet) else first


def load_aim_sessions(project_root):
    frames = _load_aim_frames(project_root)
    segments = [(number, start, stop) for number, frame in frames.items() for start, stop in segment_runs(frame["yaw"], AIM_HZ)]
    segments.sort(key=lambda segment: (frames[segment[0]].attrs["clock_s"], segment[1]))
    return frames, segments, _level_accelerometer(frames, segments)


def cut_course_runs(frames, segments):
    recordings = [number for number, _, _ in segments]
    runs = []
    for index, (number, start, stop) in enumerate(segments):
        repeat = "ab"[recordings[:index].count(number)] if recordings.count(number) > 1 else ""
        launch = _launch_sample(frames[number]["long_g"], start)
        runs.append(CourseRun(f"{number}{repeat}", number, frames[number].iloc[launch:stop].reset_index(drop=True)))
    return runs


def run_duration_s(run):
    smooth = gaussian_filter1d(run.frame["long_g"], 0.1 * AIM_HZ)
    switches = [
        index
        for index in np.flatnonzero((smooth[:-1] > 0) & (smooth[1:] <= 0))
        if smooth[max(0, index - 2 * AIM_HZ) : index + 1].max() >= 0.3 and smooth[index : index + 30].min() <= -0.2
    ]
    return switches[-1] / AIM_HZ


def _pressure_baseline(frame):
    spline = SplineTransformer(degree=3, knots=OIL_KNOTS, extrapolation="constant").fit(OIL_KNOTS).transform(frame[["rpm"]].to_numpy())
    return np.column_stack([spline, (frame["oil_temp"] - 85) / 20])


def _chassis_load(frame):
    return np.column_stack(
        [
            _rolling_mean(np.clip(-frame["long_g"], 0, None), AIM_HZ // 2),
            _rolling_mean(np.abs(frame["lat_g"]), AIM_HZ // 2),
            _rolling_mean(np.clip(frame["long_g"], 0, None), AIM_HZ // 2),
        ]
    )


def fit_oil_pressure(run, minimum_rpm):
    frame = run.frame
    load = _chassis_load(frame)
    used = (frame["rpm"] >= minimum_rpm).to_numpy()
    baseline = _pressure_baseline(frame)
    baseline = baseline[:, (np.abs(baseline[used]) > 1e-6).sum(axis=0) > 15]
    coefficients = np.linalg.lstsq(np.column_stack([baseline, load])[used], frame["oil_pressure"][used], rcond=None)[0]
    expected = baseline @ coefficients[: baseline.shape[1]]
    return dict(zip(LOADS, coefficients[baseline.shape[1] :])), expected


def held_out_pressure_fit(runs, minimum_rpm=5000):
    """R2 on a run left out of fitting, against that run's own mean pressure."""
    tables = []
    for run in runs:
        used = (run.frame["rpm"] >= minimum_rpm).to_numpy()
        tables.append((_pressure_baseline(run.frame)[used], _chassis_load(run.frame)[used], run.frame["oil_pressure"].to_numpy()[used]))
    models = {"rpm_and_temperature": (), "with_braking": ("braking",), "with_other_loads": ("cornering", "accelerating"), "with_all_loads": LOADS}
    scores = {}
    for name, loads in models.items():
        columns = [LOADS.index(load) for load in loads]
        designs = [np.column_stack([baseline, load[:, columns]]) for baseline, load, _ in tables]
        scores[name] = []
        for held_out, (_, _, pressure) in enumerate(tables):
            training = [index for index in range(len(tables)) if index != held_out]
            weights = np.linalg.lstsq(np.vstack([designs[index] for index in training]), np.concatenate([tables[index][2] for index in training]), rcond=None)[0]
            residual = pressure - designs[held_out] @ weights
            scores[name].append(float(1 - np.sum(residual**2) / np.sum((pressure - pressure.mean()) ** 2)))
    return {name: {"mean": float(np.mean(values)), "by_run": values} for name, values in scores.items()}


def _with_full_window(indexes, window, length):
    return indexes[(indexes + window[0] >= 0) & (indexes + window[-1] < length)]


def _brake_onsets(brake, window):
    held = pd.Series(brake).rolling(AIM_HZ).max().shift(1).to_numpy() < BRAKE_ON_BAR
    crossing = np.flatnonzero(held & (brake >= BRAKE_ON_BAR))
    return [int(index) for index in _with_full_window(crossing, window, len(brake)) if brake[index : index + AIM_HZ // 2].max() >= 5]


def braking_event_study(runs, draws, rng):
    """Difference in differences: pressure change after brakes go on, minus change at matched moments without braking."""
    window = np.arange(-AIM_HZ, 2 * AIM_HZ + 1)
    before, after = (window >= -20) & (window < -10), (window >= 4) & (window <= 16)
    frames = [run.frame for run in runs]
    pressures = [frame["oil_pressure"].to_numpy() for frame in frames]
    designs, brake_free = [], []
    for position, frame in enumerate(frames):
        recent_brake = frame["brake"].rolling(AIM_HZ, min_periods=1).max()
        brake_free.append(((recent_brake < BRAKE_ON_BAR) & (frame["rpm"] >= 3000)).to_numpy())
        run_level = np.eye(len(runs))[np.full(len(frame), position)]
        designs.append(np.column_stack([_pressure_baseline(frame), run_level]))
    training_design = np.vstack([design[free] for design, free in zip(designs, brake_free)])
    training_pressure = np.concatenate([pressure[free] for pressure, free in zip(pressures, brake_free)])
    weights = np.linalg.lstsq(training_design, training_pressure, rcond=None)[0]
    residuals = [pressure - design @ weights for pressure, design in zip(pressures, designs)]

    def path(run, index):
        values = residuals[run][index + window]
        return values - values[before].mean()

    def conditions(run, index):
        part = frames[run].iloc[index + window]
        cornering = part["lat_g"].abs()
        return [part["rpm"][before].mean() / 500, part["rpm"][after].mean() / 500, cornering[before].mean() / 0.4, cornering[after].mean() / 0.3, part["oil_temp"].iloc[0] / 5]

    onsets, control_conditions, control_paths = [], [], []
    for run, frame in enumerate(frames):
        brake = frame["brake"].to_numpy()
        onsets.append([index for index in _brake_onsets(brake, window) if conditions(run, index)[0] >= 10])
        for index in range(AIM_HZ, len(frame) - window[-1], 4):
            if brake[index - AIM_HZ : index + 17].max() < BRAKE_ON_BAR:
                condition = conditions(run, index)
                if condition[0] >= 10:
                    control_conditions.append(condition)
                    control_paths.append(path(run, index))
    control_conditions, control_paths = np.array(control_conditions), np.array(control_paths)
    effect_paths, matched = [], 0
    for run, indexes in enumerate(onsets):
        differences = []
        for index in indexes:
            distance = np.linalg.norm(control_conditions - conditions(run, index), axis=1)
            nearest = np.argsort(distance)[:3]
            nearest = nearest[distance[nearest] <= 2]
            if len(nearest):
                differences.append(path(run, index) - control_paths[nearest].mean(axis=0))
        matched += len(differences)
        effect_paths.append(np.mean(differences, axis=0))
    effect_paths = np.array(effect_paths)

    def unmatched(shifts):
        means = []
        for run, (indexes, shift) in enumerate(zip(onsets, shifts)):
            moved = (np.array(indexes) + shift) % len(frames[run])
            means.append(np.mean([path(run, index)[after].mean() for index in _with_full_window(moved, window, len(frames[run]))]))
        return float(np.mean(means))

    placebo = [unmatched([rng.integers(3 * AIM_HZ, len(frame) - 3 * AIM_HZ) for frame in frames]) for _ in range(draws)]
    return {
        "change_bar": _unit_effect(effect_paths[:, after].mean(axis=1)),
        "pre_trend_bar": _unit_effect(effect_paths[:, (window >= -10) & (window < 0)].mean(axis=1)),
        "onsets": sum(map(len, onsets)),
        "matched": matched,
        "unmatched_change_bar": unmatched([0] * len(runs)),
        "placebo_range_bar": np.quantile(placebo, [0.025, 0.975]).tolist(),
        "window_s": (window / AIM_HZ).tolist(),
        "effect_by_run": effect_paths.tolist(),
    }


def same_place_effect(runs, course, minimum_rpm=5000):
    """Place and run fixed effects: does run that brakes harder at one place lose more pressure there?"""
    places = np.arange(0, course["distance_m"][-1], PLACE_STEP_M)
    columns = []
    for run, index in zip(runs, course["index"]):
        _, expected = fit_oil_pressure(run, 3000)
        throttle = _rolling_mean(run.frame["throttle"], AIM_HZ // 2) / 100
        signals = np.column_stack([run.frame["oil_pressure"] - expected, _chassis_load(run.frame), throttle, run.frame["rpm"]])
        columns.append(np.column_stack([np.interp(places, course["distance_m"], _at_places(signal, index)) for signal in signals.T]))
    table = np.array(columns)
    table = table[:, (table[:, :, -1] >= minimum_rpm).all(axis=0), :-1]
    slopes = np.array([np.linalg.lstsq(run[:, 1:], run[:, 0], rcond=None)[0] for run in _double_center(table)])
    return {"places": int(table.shape[1]), **{f"{load}_bar_per_g": _unit_effect(slopes[:, column]) for column, load in enumerate(LOADS)}}


def _braking_events(frame):
    smooth = _rolling_mean(frame["long_g"], 3, center=True)
    events = []
    for index in np.flatnonzero((smooth[1:] < -0.4) & (smooth[:-1] >= -0.4)) + 1:
        if index < 20 or index > len(frame) - 42 or (events and index - events[-1] <= 2 * AIM_HZ):
            continue
        if not (smooth[index - 10 : index] < -0.4).any() and frame["rpm"].iloc[index] >= 7000 and smooth[index : index + 10].mean() < -0.5:
            events.append(int(index))
    return events


def oil_pressure_under_braking(runs):
    fits = [fit_oil_pressure(run, 5000) for run in runs]
    window = np.arange(-20, 41)
    measured, expected, event_count = [], [], 0
    for run, (_, baseline) in zip(runs, fits):
        events = _braking_events(run.frame)
        event_count += len(events)
        measured.append(np.mean([run.frame["oil_pressure"].to_numpy()[event + window] for event in events], axis=0))
        expected.append(np.mean([baseline[event + window] for event in events], axis=0))
    mean_measured = np.mean(measured, axis=0)
    lowest = int(mean_measured.argmin())
    return {
        "braking_bar_per_g": _unit_effect([slopes["braking"] for slopes, _ in fits]),
        "cornering_bar_per_g": _unit_effect([slopes["cornering"] for slopes, _ in fits]),
        "events": event_count,
        "lowest_bar": float(mean_measured[lowest]),
        "expected_bar": float(np.mean(expected, axis=0)[lowest]),
        "lowest_at_s": float(window[lowest] / AIM_HZ),
        "window_s": (window / AIM_HZ).tolist(),
        "measured_by_run": np.array(measured).tolist(),
        "expected_by_run": np.array(expected).tolist(),
    }


def _peaks_by_second(frame):
    second = np.arange(len(frame)) // AIM_HZ
    peaks = pd.DataFrame(
        {
            "raw_lateral": frame["lateral"].abs(),
            "raw_inline": frame["inline"].abs(),
            "raw_braking": np.clip(frame["inline"], 0, None),
            "cornering": frame["lat_g"].abs(),
            "braking": np.clip(-frame["long_g"], 0, None),
        }
    ).groupby(second).max()
    revving = frame["rpm"].groupby(second).mean() >= DASHBOARD_RPM
    dipping = revving & (frame["oil_pressure"].groupby(second).min() < DASHBOARD_DIP_BAR)
    return peaks, dipping, revving & ~dipping


def recheck_cornering_claim(frames, recordings):
    """Earlier dashboard compared low-oil seconds with whole-session averages. Compare with other high-rpm seconds too."""
    recordings = sorted(set(recordings))
    means = {"low_oil": [], "same_rpm": [], "whole_session": []}
    seconds = []
    for number in recordings:
        peaks, dipping, steady = _peaks_by_second(frames[number])
        seconds.append(int(dipping.sum()))
        means["low_oil"].append(peaks[dipping].mean())
        means["same_rpm"].append(peaks[steady].mean())
        means["whole_session"].append(peaks.mean())
    tables = {group: pd.DataFrame(rows) for group, rows in means.items()}
    row = recordings.index(DASHBOARD_RECORDING)
    return {
        "recordings": recordings,
        "low_oil_seconds": seconds,
        "dashboard": {"seconds": seconds[row], **{group: table.iloc[row].to_dict() for group, table in tables.items()}},
        "by_recording": {group: table.to_dict("list") for group, table in tables.items()},
        "mean": {group: table.mean().to_dict() for group, table in tables.items()},
    }


def estimate_speed(yaw_rad_s, long_g, lat_g):
    """Smoothed speed (m/s) from two facts: acceleration changes speed, and lateral g = speed x yaw rate."""
    step = 1 / AIM_HZ
    count = len(yaw_rad_s)
    identity = sparse.identity(count, format="csr")
    difference = sparse.diags([-np.ones(count - 1), np.ones(count - 1)], [0, 1], shape=(count - 1, count), format="csr")
    empty, short = sparse.csr_matrix((count, count)), sparse.csr_matrix((count - 1, count))
    first, blank = identity[:1], sparse.csr_matrix((1, count))
    long_weight, lat_weight, drift_weight = 1 / (0.5 * np.sqrt(step)), 1 / (2.0 * np.sqrt(0.25 / step)), 1 / (0.1 * np.sqrt(step))
    system = sparse.vstack(
        [
            sparse.hstack([difference, step * identity[:-1], short]) * long_weight,
            sparse.hstack([sparse.diags(yaw_rad_s), empty, identity]) * lat_weight,
            sparse.hstack([short, difference, short]) * drift_weight,
            sparse.hstack([short, short, difference]) * drift_weight,
            sparse.hstack([first, blank, blank]) / 0.2,
            sparse.hstack([blank, first, blank]) / 0.3,
            sparse.hstack([blank, blank, first]) / 0.5,
        ]
    ).tocsr()
    target = np.concatenate([long_g[1:] * GRAVITY * step * long_weight, lat_g * GRAVITY * lat_weight, np.zeros(2 * (count - 1) + 3)])
    return spsolve((system.T @ system).tocsc(), system.T @ target)[:count]


def time_warp(reference, target):
    cost = ((reference[:, None] - target[None]) ** 2).sum(axis=2)
    rows, columns = cost.shape
    total = np.full((rows, columns), np.inf)
    total[0, 0] = cost[0, 0]
    steps = np.zeros((rows, columns), dtype=int)
    for row in range(1, rows):
        options = np.full((3, columns), np.inf)
        options[0, 1:] = total[row - 1, :-1]
        options[1, 2:] = total[row - 1, :-2]
        if row > 1:
            options[2, 1:] = total[row - 2, :-1] + cost[row - 1, 1:]
        steps[row] = options.argmin(axis=0)
        total[row] = options.min(axis=0) + cost[row]
    row, column = rows - 1, int(total[-1].argmin())
    path = [(row, column)]
    while row > 0:
        row_step, column_step = ((1, 1), (1, 2), (2, 1))[steps[row, column]]
        row, column = row - row_step, column - column_step
        path.append((row, column))
    path = np.array(path[::-1])
    return np.interp(np.arange(rows), path[:, 0], path[:, 1]), float(total[-1].min() / rows)


def align_course(runs, reference=None):
    """Match runs by yaw rate and heading only. Returns sample index of every run at shared course places."""
    features, ends = [], []
    for run in runs:
        yaw = run.frame["yaw"].to_numpy()
        idle = pd.Series(run.frame["rpm"] < 4500).rolling(AIM_HZ).sum().to_numpy() >= AIM_HZ
        idle = np.flatnonzero(idle[60 * AIM_HZ :])
        finish = 60 * AIM_HZ + int(idle[0]) - AIM_HZ if len(idle) else len(yaw)
        end = int(np.flatnonzero(np.abs(yaw[:finish]) > 25)[-1]) + 1
        smooth = gaussian_filter1d(yaw, 4)
        features.append(np.column_stack([smooth / np.sqrt(np.mean(smooth[:end] ** 2)), np.cumsum(yaw) / AIM_HZ / 30])[: finish + AIM_HZ : 2])
        ends.append(end // 2)
    if reference is None:
        cost = np.array([[time_warp(a[:end], b)[1] for b in features] for a, end in zip(features, ends)])
        reference = int((cost + cost.T).sum(axis=1).argmin())
    template = features[reference][: ends[reference]]
    return np.array([2 * time_warp(template, feature)[0] for feature in features])


def _at_places(values, sample_index):
    return np.interp(sample_index, np.arange(len(values)), values)


def build_course(runs, reference=None):
    index = align_course(runs, reference)
    speeds, headings = [], []
    for run, places in zip(runs, index):
        frame = run.frame
        turning = np.corrcoef(frame["lat_g"], frame["yaw"])[0, 1]
        yaw = np.radians(frame["yaw"].to_numpy())
        speed = estimate_speed(yaw, frame["long_g"].to_numpy(), np.sign(turning) * frame["lat_g"].to_numpy())
        speeds.append(_at_places(speed, places))
        headings.append(_at_places(np.cumsum(yaw) / AIM_HZ, places))
    travelled = np.mean(speeds, axis=0) * np.gradient(index.mean(axis=0)) / AIM_HZ
    distance = np.concatenate(([0.0], np.cumsum(np.clip(travelled, 1e-3, None))[:-1]))
    path = np.cumsum(travelled * np.exp(1j * np.mean(headings, axis=0)))
    return {"index": index, "distance_m": distance, "path": path}


def _repeatability(profiles):
    centered = profiles - profiles.mean(axis=1, keepdims=True)
    total = centered.sum(axis=0)
    others = total - centered
    others = others - others.mean(axis=1, keepdims=True)
    return float(np.mean((centered * others).sum(axis=1) / np.sqrt((centered**2).sum(axis=1) * (others**2).sum(axis=1))))


def oil_loss_by_place(runs, course, draws, rng):
    grid = np.arange(0, course["distance_m"][-1], PLACE_STEP_M)
    deficit, shortfalls = [], []
    for run, index in zip(runs, course["index"]):
        _, expected = fit_oil_pressure(run, 3000)
        shortfall = gaussian_filter1d(expected - run.frame["oil_pressure"], 2)
        shortfalls.append(shortfall)
        deficit.append(np.interp(grid, course["distance_m"], _at_places(shortfall, index)))
    deficit = np.array(deficit)
    observed = _repeatability(deficit)
    null = np.array([_repeatability(np.array([np.roll(row, rng.integers(deficit.shape[1])) for row in deficit])) for _ in range(draws)])
    shared = int(course["index"][:, -1].min())
    same_clock = np.array([shortfall[:shared] for shortfall in shortfalls])
    inside_minus_outside = []
    for held_out in range(len(deficit)):
        zone = np.delete(deficit, held_out, axis=0).mean(axis=0) >= ZONE_DEFICIT_BAR
        inside_minus_outside.append(deficit[held_out, zone].mean() - deficit[held_out, ~zone].mean())
    mean_deficit = deficit.mean(axis=0)
    zones = spans(mean_deficit >= ZONE_DEFICIT_BAR, 3)
    in_zone = np.zeros(len(grid), dtype=bool)
    for start, stop in zones:
        in_zone[start:stop] = True
    loss = np.clip(deficit, 0, None)
    return {
        "repeatability_r": observed,
        "same_clock_r": _repeatability(same_clock),
        "null_q95": float(np.quantile(null, 0.95)),
        "p_value": float((1 + np.sum(null >= observed)) / (1 + draws)),
        "held_out_gap_bar": _unit_effect(inside_minus_outside),
        "zones": [{"start_m": float(grid[start]), "end_m": float(grid[stop - 1]), "deficit_by_run": deficit[:, start:stop].mean(axis=1).tolist()} for start, stop in zones],
        "zone_course_share": float(in_zone.mean()),
        "zone_loss_share": float(loss[:, in_zone].sum() / loss.sum()),
        "course_length_m": float(course["distance_m"][-1]),
        "mean_deficit": mean_deficit.tolist(),
        "path_x": np.interp(grid, course["distance_m"], course["path"].real).tolist(),
        "path_y": np.interp(grid, course["distance_m"], course["path"].imag).tolist(),
    }


def _double_center(table):
    return table - table.mean(axis=0) - table.mean(axis=1, keepdims=True) + table.mean(axis=(0, 1))


def paired_profile_test(first, second):
    """Mean within-run correlation of two run x sector tables, against every re-pairing of runs."""
    count = len(first)
    table = np.array([[np.corrcoef(a, b)[0, 1] for b in second] for a in first])
    null = table[np.arange(count), np.array(list(permutations(range(count))))].mean(axis=1)
    return float(null[0]), float(np.mean(np.abs(null) >= abs(null[0]) - 1e-12))


def _sector_bounds(course, sectors):
    edges = np.linspace(0, course["distance_m"][-1], sectors + 1)
    return np.array([np.interp(edges, course["distance_m"], index) for index in course["index"]])


def _sector_time(bounds):
    return 100 * _double_center(np.log(np.diff(bounds)))


def _sector_coasting(runs, bounds):
    shares = []
    for run, edges in zip(runs, np.round(bounds).astype(int)):
        lifted = ((run.frame["throttle"] < COASTING_THROTTLE_PCT) & (run.frame["brake"] < COASTING_BRAKE_BAR)).to_numpy()
        shares.append([100 * lifted[start:stop].mean() for start, stop in zip(edges[:-1], edges[1:])])
    return _double_center(np.array(shares))


def sector_tables(runs, course, sectors=SECTORS):
    bounds = _sector_bounds(course, sectors)
    return _sector_time(bounds), _sector_coasting(runs, bounds)


def alignment_artifact_correlations(runs, course, error_s, draws, rng):
    """Correlation left when pace comes from another run but both tables share the same misplaced sector edges."""
    bounds = _sector_bounds(course, SECTORS)
    length = bounds[:, -1:]
    correlations = []
    while len(correlations) < draws:
        donor = rng.permutation(len(runs))
        if (donor == np.arange(len(runs))).any():
            continue
        error = rng.normal(0, error_s * AIM_HZ, bounds.shape)
        error[:, [0, -1]] = 0
        lost = _sector_time(bounds[donor] / length[donor] * length + error)
        coasting = _sector_coasting(runs, bounds + error)
        correlations.append(np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(lost, coasting)]))
    return np.array(correlations)


def time_lost_coasting(runs, course, rng):
    lost, coasting = sector_tables(runs, course)
    observed, p_value = paired_profile_test(lost, coasting)
    slopes = [10 * np.polyfit(x, y, 1)[0] for x, y in zip(coasting, lost)]
    references = [paired_profile_test(*sector_tables(runs, build_course(runs, reference))) for reference in range(len(runs))]
    return {
        "r": observed,
        "p_value": p_value,
        "pct_time_per_10_points": _unit_effect(slopes),
        "sector_counts": {str(count): paired_profile_test(*sector_tables(runs, course, count)) for count in (8, 13, 20)},
        "alignment_references": {run.id: result for run, result in zip(runs, references)},
        "alignment_artifact_q95": float(np.quantile(alignment_artifact_correlations(runs, course, 0.5, 200, rng), 0.95)),
        "lost_pct": lost.tolist(),
        "coasting_points": coasting.tolist(),
        "run_ids": [run.id for run in runs],
    }


def battery_dips_at_shifts(runs):
    window = np.arange(-10, 21)
    excess, dips, matched, traces = [], 0, 0, []
    for run in runs:
        battery = run.frame["battery"]
        drop = (battery.rolling(41, center=True, min_periods=1).median() - battery).to_numpy()
        onsets = []
        for start, stop in spans(drop > DIP_VOLTS):
            if not onsets or start - onsets[-1][1] >= 5:
                onsets.append([start, stop])
            else:
                onsets[-1][1] = stop
        onsets = np.array([start for start, _ in onsets])
        presses = np.sort([start for name in ("button_1", "button_2") for start, _ in spans(run.frame[name] > PRESS_LEVEL)])
        near = np.abs(np.arange(len(drop))[:, None] - presses).min(axis=1) <= AIM_HZ // 2
        chance = np.mean([near[(onsets + shift) % len(near)].mean() for shift in range(100, len(near) - 99)])
        excess.append(100 * (near[onsets].mean() - chance))
        dips += len(onsets)
        matched += int(near[onsets].sum())
        usable = presses[(presses >= 10) & (presses < len(drop) - 21)]
        traces.append(np.mean([-drop[press + window] for press in usable], axis=0).tolist())
    return {"dips": dips, "matched": matched, "excess_points": _unit_effect(excess), "window_s": (window / AIM_HZ).tolist(), "trace_by_run": traces}


def fuel_error_by_throttle(runs, delay=5):
    bins = {"5-20%": (5, 20), "20-30%": (20, 30), "30-50%": (30, 50), "70-100%": (70, 101)}
    errors = {label: [] for label in bins}
    for run in runs:
        frame = run.frame
        interrupted = ((frame["fuel_cut"] > 0.5) | (frame["limiter"] > 0.5)).rolling(AIM_HZ, min_periods=1).max().to_numpy() > 0
        error = (frame["lambda"] - frame["lambda_target"]).to_numpy()
        throttle = frame["throttle"].shift(delay, fill_value=frame["throttle"].iloc[0]).to_numpy()
        for label, (low, high) in bins.items():
            errors[label].append(error[~interrupted & (throttle >= low) & (throttle < high)].mean())
    return {label: _unit_effect(values) for label, values in errors.items()}


def load_ev_sessions(project_root):
    specification = resolve_dataset("drive_day_2026", project_root)
    unique = {}
    for path in discover_csvs(specification.raw_root):
        unique.setdefault(file_sha256(path), path)
    recordings = []
    for path in unique.values():
        recording = load_recording(path, specification)
        start = pd.to_timedelta(str(recording["Time"].iloc[0])).total_seconds()
        recordings.append((start, start + float(recording["elapsed_s"].iloc[-1]), _numeric_channels(recording, EV_CHANNELS)))
    recordings.sort(key=lambda recording: recording[0])
    sessions, previous_end = [], -np.inf
    for start, end, frame in recordings:
        # Files closer than 30 s are one drive split by the logger, not independent units.
        if start - previous_end > 30:
            sessions.append([])
        previous_end = end
        if (frame["volts"] > 50).mean() > 0.5 and (frame["rpm"].abs() > 300).sum() >= 50:
            sessions[-1].append(frame)
    return [session for session in sessions if session]


def find_hard_pulls(sessions):
    pulls = []
    for number, session in enumerate(sessions):
        for frame in session:
            current, fault = frame["ac_current"].to_numpy(), frame["fault"].to_numpy()
            for start, stop in spans((current > 100) & (fault == 0)):
                if current[start:stop].max() >= HARD_PULL_A and not (fault[max(0, start - 2 * EV_HZ) : start] != 0).any():
                    pulls.append({"session": number, "peak_a": float(current[start:stop].max()), "tripped": bool((fault[stop : stop + 4] == FAULT_CODE).any())})
    return pd.DataFrame(pulls)


def fault_trips_at_high_current(pulls, draws, rng):
    differences, null = [], []
    for _, session in pulls.groupby("session"):
        peaks, tripped = session["peak_a"].to_numpy(), session["tripped"].to_numpy()
        count = int(tripped.sum())
        if not 0 < count < len(peaks):
            continue
        differences.append(peaks[tripped].mean() - peaks[~tripped].mean())
        chosen = peaks[np.argsort(rng.random((draws, len(peaks))), axis=1)[:, :count]].sum(axis=1)
        null.append(chosen / count - (peaks.sum() - chosen) / (len(peaks) - count))
    observed = float(np.mean(differences))
    null = np.mean(null, axis=0)
    low, high = t_interval(differences)
    above = pulls["peak_a"] >= TRIP_CURRENT_A
    below_trips, below_pulls = int(pulls["tripped"][~above].sum()), int((~above).sum())
    return {
        "difference_a": observed,
        "low": low,
        "high": high,
        "informative_sessions": len(differences),
        "p_value": float((1 + np.sum(np.abs(null) >= abs(observed) - 1e-9)) / (1 + draws)),
        "below": [below_trips, below_pulls],
        "above": [int(pulls["tripped"][above].sum()), int(above.sum())],
        "below_rate_upper": float(stats.binomtest(below_trips, below_pulls).proportion_ci().high),
        "pulls": pulls.to_dict("list"),
    }


def pack_resistance(sessions, horizon=EV_HZ):
    ohms = []
    for session in sessions:
        current_steps, voltage_steps = [], []
        for frame in session:
            volts, current = frame["volts"].to_numpy(), frame["pack_current"].to_numpy()
            invalid = (volts <= 50) | (frame["fault"].to_numpy() == 2) | ~np.isfinite(volts + current)
            usable = ~(pd.Series(invalid).rolling(101, center=True, min_periods=1).max().to_numpy() > 0)
            both = usable[horizon:] & usable[:-horizon]
            current_steps.append((current[horizon:] - current[:-horizon])[both])
            voltage_steps.append((volts[horizon:] - volts[:-horizon])[both])
        ohms.append(-np.polyfit(np.concatenate(current_steps), np.concatenate(voltage_steps), 1)[0])
    peak = max(frame["pack_current"].max() for session in sessions for frame in session)
    return {**_unit_effect(ohms), "peak_pack_current_a": float(peak), "loss_kw_at_peak": float(np.mean(ohms) * peak**2 / 1000)}


def build_insights(project_root, draws=4999, seed=2026):
    rng = np.random.default_rng(seed)
    frames, segments, mount_deg = load_aim_sessions(project_root)
    runs = cut_course_runs(frames, segments)
    course = build_course(runs)
    sessions = load_ev_sessions(project_root)
    return {
        "run_ids": [run.id for run in runs],
        "logger_mount_deg": mount_deg,
        "run_duration_s": {run.id: run_duration_s(run) for run in runs},
        "oil_braking": oil_pressure_under_braking(runs),
        "cornering_claim": recheck_cornering_claim(frames, [run.recording for run in runs]),
        "oil_held_out_r2": held_out_pressure_fit(runs),
        "oil_event_study": braking_event_study(runs, min(draws, 999), rng),
        "oil_same_place": same_place_effect(runs, course),
        "oil_places": oil_loss_by_place(runs, course, draws, rng),
        "coasting": time_lost_coasting(runs, course, rng),
        "battery_dips": battery_dips_at_shifts(runs),
        "fuel_error": fuel_error_by_throttle(runs),
        "fault_trips": fault_trips_at_high_current(find_hard_pulls(sessions), 4 * draws + 4, rng),
        "pack_resistance_ohm": pack_resistance(sessions),
        "ev_sessions": len(sessions),
    }


def correct_for_all_questions(p_values):
    values = list(p_values.values())
    return {key: {"p": float(p), "bh": float(bh), "holm": float(step)} for (key, p), bh, step in zip(p_values.items(), benjamini_hochberg(values), holm(values))}
