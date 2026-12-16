import json
from pathlib import Path

from .insights import build_insights, correct_for_all_questions
from .plotting_insights import render_insight_figures


# p-values for questions not rebuilt in this module: larger of analyst's and independent checker's value.
LEDGER = {
    "oil_braking": ("2023", "Does braking or cornering cost oil pressure?", "Braking yes, cornering no", None),
    "oil_places": ("2023", "Is oil pressure lost at same places each run?", "Yes", None),
    "coasting": ("2023", "Do runs lose time where they coast?", "Yes, as association", None),
    "battery_dips": ("2023", "What causes 2 V battery dips?", "Shift-button presses", None),
    "fault_trips": ("2026", "When does fault 4 trip?", "Only in pulls reaching about 300 A", None),
    "inverter_temperature": ("2026", "Can inverter temperature be tracked from current and coolant?", "Yes, to 1.5 C in unseen sessions; motor not shown", 0.0098),
    "pack_resistance": ("2026", "Does pack resistance change over evening?", "First outing higher; no steady trend", 0.0033),
    "fueling": ("2023", "Does mixture shift when throttle opens?", "Yes, from too rich up to target", 0.0234),
    "shift_buttons": ("2023", "Are two unlabelled channels shift buttons?", "Yes; one is upshift, other probably downshift", 0.0121),
    "run_finish": ("2023", "Can each run's finish be located?", "Yes, within about 0.5 s", 0.0167),
    "body_roll": ("2023", "How much does car roll per g?", "About 0.75 deg per g", 0.000025),
    "oil_warmup": ("2023", "Can oil temperature be reconstructed?", "Yes, to about 2 C; simple warm-up curve is enough", 0.0078),
    "grip_use": ("2023", "Do faster runs use more grip?", "Yes, but that is pace restated", 0.0011),
    "throttle_use": ("2023", "Do faster runs use more throttle?", "Yes; driver or stint could explain it", 0.0043),
    "driving_style": ("2023", "Does each run carry its own style?", "Style follows session phase, not proven per driver", 0.00007),
    "course_map": ("2023", "Does rebuilt speed make a better map?", "No better than one constant speed", 0.0363),
    "oil_vs_pace": ("2023", "Do faster runs spend longer at low oil pressure?", "Suggestive only", 0.0279),
    "gear_guess": ("2023", "Can gear be inferred from RPM?", "Not shown", 0.0859),
    "evening_fade": ("2026", "Did EV lose acceleration over evening?", "Not shown; test weak", 0.0915),
    "shifts_vs_pace": ("2023", "Do faster runs shift more?", "Not shown", 0.125),
    "acceleration_model": ("2026", "Does current predict acceleration?", "Not shown", 0.349),
    "bad_sector": ("2023", "Is one sector where everyone loses time?", "Not shown; one bad corner could be missed", 0.384),
}
# Best of three related measures was kept for these, so raw p is multiplied by three.
RELATED_MEASURES = {"oil_braking": 3, "coasting": 3}


def question_p_values(insights):
    computed = {
        "oil_braking": insights["oil_braking"]["braking_bar_per_g"]["p_value"],
        "oil_places": insights["oil_places"]["p_value"],
        "coasting": insights["coasting"]["p_value"],
        "battery_dips": insights["battery_dips"]["excess_points"]["p_value"],
        "fault_trips": insights["fault_trips"]["p_value"],
    }
    return {
        key: min(1.0, RELATED_MEASURES.get(key, 1) * computed[key]) if key in computed else recorded
        for key, (_, _, _, recorded) in LEDGER.items()
    }


def _p_text(value):
    return f"{value:.4f}" if value >= 0.0001 else f"{value:.6f}"


def _range_text(effect, digits=2, scale=1.0):
    ends = sorted((scale * effect["low"], scale * effect["high"]))
    return f"{ends[0]:.{digits}f} to {ends[1]:.{digits}f}"


def _ledger_table(corrected):
    lines = ["| Question | Car | Answer | p | p after correction |", "|---|---|---|---:|---:|"]
    for key, values in sorted(corrected.items(), key=lambda item: item[1]["p"]):
        car, question, answer, _ = LEDGER[key]
        lines.append(f"| {question} | {car} | {answer} | {_p_text(values['p'])} | {_p_text(values['bh'])} |")
    return "\n".join(lines)


def render_insights_markdown(insights):
    corrected = correct_for_all_questions(question_p_values(insights))
    adjusted = {key: _p_text(values["bh"]) for key, values in corrected.items()}
    oil, places, coasting = insights["oil_braking"], insights["oil_places"], insights["coasting"]
    dips, trips, fuel, pack = insights["battery_dips"], insights["fault_trips"], insights["fuel_error"], insights["pack_resistance_ohm"]
    fit = insights["oil_held_out_r2"]
    event, place = insights["oil_event_study"], insights["oil_same_place"]
    loads = insights["low_oil_loads"]["mean"]
    braking = oil["braking_bar_per_g"]
    gap = places["held_out_gap_bar"]
    slope = coasting["pct_time_per_10_points"]
    references = [p_value for _, p_value in coasting["alignment_references"].values()]
    durations = insights["run_duration_s"]
    fastest, slowest = min(durations, key=durations.get), max(durations, key=durations.get)
    passed = sum(values["bh"] < 0.05 for values in corrected.values())
    return f"""# What the telemetry says about the cars

Five findings from {len(insights['run_ids'])} autocross runs (2023 combustion car) and {insights['ev_sessions']} drive sessions (2026 EV). Lap detection is covered in [findings.md](findings.md).

| | Finding | Size | p after correction |
|---|---|---|---:|
| 1 | Oil pressure falls when the 2023 car brakes; no loss was found in cornering | {-braking['mean']:.1f} bar lost per g | {adjusted['oil_braking']} |
| 2 | It happens at largely the same places from run to run | {places['zone_loss_share']:.0%} of the loss on {places['zone_course_share']:.0%} of the course | {adjusted['oil_places']} |
| 3 | Runs lose time where the driver coasts | {slope['mean']:.0f}% slower per 10 points of coasting | {adjusted['coasting']} |
| 4 | The 2 V battery dips are gear shifts | {dips['matched']} of {dips['dips']} dips | {adjusted['battery_dips']} |
| 5 | EV fault 4 trips only near 300 A and above | {trips['above'][0]} of {trips['above'][1]} pulls, against {trips['below'][0]} of {trips['below'][1]} | {adjusted['fault_trips']} |

Corrected p uses Benjamini-Hochberg over all {len(corrected)} questions; {passed} stay below 0.05. With 8 runs the smallest possible sign-flip p is 0.0078.

## 1. Oil pressure falls under braking

![Oil pressure in braking](figures/insight-oil-braking.png)

- **Found:** above 5,000 rpm, oil pressure drops {-braking['mean']:.1f} bar per g of braking (95% interval {_range_text(braking, 1, -1)}), in 8 of 8 runs. In a typical hard stop it falls to {oil['lowest_bar']:.1f} bar where {oil['expected_bar']:.1f} is expected, {oil['lowest_at_s']:.1f} s after the brakes bite.
- **Matched event study:** after the brakes go on, pressure falls {-event['change_bar']['mean']:.2f} bar more than at moments matched on RPM, cornering and oil temperature (95% interval {_range_text(event['change_bar'], 2, -1)}), in 8 of 8 runs. Just before braking the two groups move together ({event['pre_trend_bar']['mean']:.2f} bar, {_range_text(event['pre_trend_bar'])}). {event['matched']} of {event['onsets']} brake onsets had a close enough match. Without matching, pressure falls {-event['unmatched_change_bar']:.2f} bar, and brake times shifted at random give {event['placebo_range_bar'][0]:.2f} to {event['placebo_range_bar'][1]:.2f}.
- **Place and run fixed effects:** with throttle held constant, braking harder at the same place costs {-place['braking_bar_per_g']['mean']:.1f} bar per g ({_range_text(place['braking_bar_per_g'], 1, -1)}). Cornering harder goes with {place['cornering_bar_per_g']['mean']:+.2f} bar per g ({_range_text(place['cornering_bar_per_g'])}), where a loss would be negative.
- **Held-out fit:** adding braking raises R² on a run left out of fitting from {fit['rpm_and_temperature']['mean']:.2f} (RPM and oil temperature) to {fit['with_braking']['mean']:.2f}. With cornering and acceleration already in the model, it rises from {fit['with_other_loads']['mean']:.2f} to {fit['with_all_loads']['mean']:.2f}.
- **Low-oil seconds:** above 8,000 rpm, braking peaks at {loads['low_oil']['braking']:.2f} g when oil is low against {loads['same_rpm']['braking']:.2f} g when it is normal. Cornering is level, {loads['low_oil']['cornering']:.2f} against {loads['same_rpm']['cornering']:.2f} g.
- **Why it matters:** bearings see near-idle pressure at about 8,000 rpm. Check the fore-aft baffle, pickup position and oil level first. Make the low-pressure alarm depend on RPM.
- **Ruled out as full explanation:** lifting off the throttle and falling revs. Pressing the pedal while parked leaves the reading unchanged, so crosstalk from the brake circuit is unlikely.
- **Limits:** no experiment was run. Drivers lift and brake within about 0.2 s of each other, so the event study measures both together. The planned test was for cornering, and it failed; braking was a planned follow-up. A cornering loss up to about 0.2 bar per g cannot be excluded. Oil surge fits the pattern and is untested.

![Braking and cornering in low-oil seconds](figures/insight-oil-loads.png)

## 2. It happens at the same places

![Where pressure is lost](figures/insight-oil-map.png)

- **Found:** one run's pressure loss along the course matches the other seven (r = {places['repeatability_r']:.2f}; 95% of chance alignments stay under {places['null_q95']:.2f}). About {len(places['zones'])} short zones, {places['zone_course_share']:.0%} of the course, hold {places['zone_loss_share']:.0%} of the loss.
- **Check on unseen runs:** zones picked from seven runs predict the eighth. Loss is {gap['mean']:.1f} bar larger inside them ({_range_text(gap, 1)}), in 8 of 8 runs.
- **How:** line runs up by yaw rate, rebuild a course map without GPS, then slide each run around the course to see what chance gives.
- **Limits:** this locates finding 1; it is not a second cause. The number of zones depends on the cut-off, map scale is uncertain by about 15%, and the map may be mirrored.

## 3. Time is lost where the driver coasts

![Coasting](figures/insight-coasting.png)

- **Found:** when a run coasts 10 points more than its own norm in a sector, that sector takes {slope['mean']:.0f}% longer ({_range_text(slope, 0)}%; r = {coasting['r']:.2f}).
- **Why it matters:** no shared slow sector showed up, though that test was weak. Each run has its own weak sectors and coasting marks them, so coach from the run's own trace.
- **How:** split the course into 10 sectors, remove each run's pace and each sector's difficulty, then compare with all 40,320 ways of pairing runs.
- **Ruled out:** misplaced sector edges. Adding 0.5 s of edge error to unrelated runs gives r below {coasting['alignment_artifact_q95']:.2f} in 95% of trials.
- **Limits:** coasting may be a symptom of a mistake, not the cause. The link holds with 8, 13 and 20 sectors and for {sum(p < 0.05 for p in references)} of {len(references)} choices of alignment reference. With four driving stints as the unit, p is 0.04, the lowest four stints allow. Total coasting does not predict total time.

## 4. Battery dips are gear shifts

![Battery dips](figures/insight-battery-dips.png)

- **Found:** {dips['matched']} of {dips['dips']} in-run dips deeper than 0.7 V fall within half a second of a press on one of two unlabelled channels, {dips['excess_points']['mean']:.0f} points more than chance ({_range_text(dips['excess_points'], 0)}).
- **Why it matters:** the dips are not a random wiring fault. The channels also recover shift timing on a car whose gear sensor is dead.
- **How:** find dips and presses separately, then slide the dips around each run to measure chance overlap.
- **Limits:** this match was found after the planned test, which agreed but was weaker. It does not show that the battery or alternator is healthy. Confirm the two channels on the wiring diagram.

## 5. EV fault 4 is a high-current trip

![Fault trips](figures/insight-fault-trips.png)

- **Found:** {trips['above'][0]} of {trips['above'][1]} pulls that reached 300 A tripped, against {trips['below'][0]} of {trips['below'][1]} weaker hard pulls. Within a session, tripped pulls peaked {trips['difference_a']:.0f} A higher ({_range_text(trips, 0)}).
- **Why it matters:** it is a load problem, with no clear sign of a low-voltage cause. Try a current cap just under 300 A and see if trips stop.
- **How:** collect every pull above 200 A, use only current logged before the fault, and shuffle the trip labels inside each session.
- **Limits:** only 11 trips, in 5 sessions, {trips['informative_sessions']} of which allow a comparison. The true rate below 300 A could be up to {trips['below_rate_upper']:.0%}. The exact threshold is not resolved, and logging at 10 Hz misses short spikes.

## Useful numbers

- **Run times:** {durations[fastest]:.1f} s (run {fastest}) to {durations[slowest]:.1f} s (run {slowest}), from launch to braking after the last corner. The longer aligned spans in findings.md include the cool-down. Treat gaps under about 1.5 s as ties; these are not official times.
- **Fuel map:** the engine runs {-fuel['5-20%']['mean']:.2f} lambda rich at 5-20% throttle ({_range_text(fuel['5-20%'], 2, -1)}) and {-fuel['20-30%']['mean']:.2f} rich at 20-30%, but is on target at 30-50% and at full throttle. Fix those cells, not the whole map. Exploratory, from one uncalibrated sensor.
- **EV pack:** battery plus wiring act like {pack['mean']:.2f} ohm ({_range_text(pack)}), which costs about {pack['loss_kw_at_peak']:.0f} kW at {pack['peak_pack_current_a']:.0f} A.

## Every question asked

{_ledger_table(corrected)}

p-values for the five findings are recomputed from raw data by `tools/build_insights.py`. The rest are recorded from the exploration, using the larger of the analyst's and checker's value.

## What limits all of this

One course, one day and about four driving stints in 2023; one evening in 2026. Drivers are unknown. Logging wheel speed, GPS, gear, driver name and EV throttle and brake would settle most open questions.

Rebuild with `.venv/Scripts/python.exe tools/build_insights.py`.
"""


def _rounded(value, digits=6):
    if isinstance(value, dict):
        return {key: _rounded(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item, digits) for item in value]
    return round(value, digits) if isinstance(value, float) else value


def write_insights(project_root):
    reports = Path(project_root) / "reports"
    insights = build_insights(project_root)
    insights["corrected_p_values"] = correct_for_all_questions(question_p_values(insights))
    (reports / "insights.json").write_text(json.dumps(_rounded(insights), indent=1) + "\n", encoding="utf-8", newline="\n")
    (reports / "insights.md").write_text(render_insights_markdown(insights), encoding="utf-8", newline="\n")
    return [reports / "insights.json", reports / "insights.md", *render_insight_figures(insights, reports / "figures")]
