import json
from pathlib import Path

from .insights import DASHBOARD_RECORDING, build_insights, correct_for_all_questions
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
    claim = insights["cornering_claim"]
    old = claim["dashboard"]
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

## How it was solved

1. **Fix the sensors first.** The 2023 logger is turned {insights['logger_mount_deg']:.0f} degrees in the car, so its raw "inline" acceleration mixes braking with cornering. Every 2023 result uses corrected axes.
2. **Write the test before looking.** Each question fixed one statistic, one null and one decision rule in advance. Findings 2 and 3 came from a second round that joined first-round results.
3. **Count runs, not samples.** Thousands of samples from one run are not independent. Tests shuffle or flip whole runs or sessions, or slide a run against itself, which keeps its natural rhythm.
4. **Try to break it.** A second analyst rebuilt each first-round result from the raw files and looked for another explanation. Most claims were narrowed. The five findings were then rebuilt once more, from raw files, for this report.
5. **Correct for all {len(corrected)} questions, including failures.** Corrected p uses Benjamini-Hochberg; {passed} of {len(corrected)} stay below 0.05.

With 8 runs the smallest possible sign-flip p is 0.0078, so read effect sizes and intervals alongside p.

## 1. Oil pressure falls under braking

![Oil pressure in braking](figures/insight-oil-braking.png)

- **Found:** above 5,000 rpm, oil pressure drops {-braking['mean']:.1f} bar per g of braking (95% interval {_range_text(braking, 1, -1)}), in 8 of 8 runs. In a typical hard stop it falls to {oil['lowest_bar']:.1f} bar where {oil['expected_bar']:.1f} is expected, {oil['lowest_at_s']:.1f} s after the brakes bite.
- **Held-out fit:** adding braking raises R² on a run left out of fitting from {fit['rpm_and_temperature']['mean']:.2f} (RPM and oil temperature) to {fit['with_braking']['mean']:.2f}, better in {sum(after > before for before, after in zip(fit['rpm_and_temperature']['by_run'], fit['with_braking']['by_run']))} of 8 runs. Against a tougher baseline that already has cornering and acceleration, it rises from {fit['with_other_loads']['mean']:.2f} to {fit['with_all_loads']['mean']:.2f}. This is prediction, not proof of cause, and was computed after the braking result was known.
- **Matched event study:** after the brakes go on, pressure falls {-event['change_bar']['mean']:.2f} bar more than at moments matched on RPM, cornering and oil temperature (95% interval {_range_text(event['change_bar'], 2, -1)}), in 8 of 8 runs. Just before braking the two groups move together ({event['pre_trend_bar']['mean']:.2f} bar, {_range_text(event['pre_trend_bar'])}). Without matching, pressure falls {-event['unmatched_change_bar']:.2f} bar, and brake times shifted at random give {event['placebo_range_bar'][0]:.2f} to {event['placebo_range_bar'][1]:.2f}. {event['matched']} of {event['onsets']} brake onsets had a close enough match.
- **Same place, different run:** with place and run fixed effects and throttle held constant, the run that brakes harder at a place loses more pressure there, {-place['braking_bar_per_g']['mean']:.1f} bar per g ({_range_text(place['braking_bar_per_g'], 1, -1)}). Cornering harder goes with {place['cornering_bar_per_g']['mean']:+.2f} bar per g ({_range_text(place['cornering_bar_per_g'])}), where a loss would be negative.
- **Can this be called a cause?** The three designs agree, but this is driving data and no experiment was run. A causal reading assumes nothing else that affects oil pressure changes along with braking. Drivers lift and brake within about 0.2 s of each other, so the event study measures both together. These checks follow up the main test and are not counted as new ones.
- **Why it matters:** bearings see near-idle pressure at about 8,000 rpm. Check the fore-aft baffle, pickup position and oil level first. Make the low-pressure alarm depend on RPM.
- **How:** predict pressure from RPM and oil temperature, then fit what braking, cornering and acceleration each take away, run by run.
- **Ruled out as full explanation:** lifting off the throttle and falling revs. Pressing the pedal while parked leaves the reading unchanged, so crosstalk from the brake circuit is unlikely.
- **Limits:** the planned test was for cornering, and it failed; braking was a planned follow-up. A small cornering loss, up to about 0.2 bar per g, cannot be excluded: the intervals here allow less, but another reasonable choice of controls allowed that much. Oil surge fits the pattern but is not proven.

### Why this was missed before

![Why it was missed](figures/insight-oil-missed.png)

The [telemetry pipeline](https://github.com/cordialApple/tiger-racing-telemetry-pipeline) dashboard saw these pressure dips first, in the same recordings, but blamed cornering. Its recording {DASHBOARD_RECORDING} numbers reproduce exactly: {old['seconds']} seconds of low oil at 8,000+ rpm, with 1-second peaks averaging {old['low_oil']['raw_lateral']:.2f} g lateral against {old['whole_session']['raw_lateral']:.2f} g for the session.

- **Wrong comparison.** The session average includes idling. Other 8,000+ rpm seconds in that recording average {old['same_rpm']['raw_lateral']:.2f} g, so high lateral g marks hard driving, not low oil.
- **Sign dropped, sensor tilted.** The dashboard used absolute g, so braking and accelerating looked alike: raw inline peaks are {claim['mean']['low_oil']['raw_inline']:.2f} g in low-oil seconds and {claim['mean']['same_rpm']['raw_inline']:.2f} g in others. Keeping the sign alone splits them, {claim['mean']['low_oil']['raw_braking']:.2f} against {claim['mean']['same_rpm']['raw_braking']:.2f} g. Undoing the {insights['logger_mount_deg']:.0f} degree turn as well widens the gap: across {len(claim['recordings'])} recordings, low-oil seconds peak at {claim['mean']['low_oil']['braking']:.2f} g of braking against {claim['mean']['same_rpm']['braking']:.2f} g; cornering is level at {claim['mean']['low_oil']['cornering']:.2f} against {claim['mean']['same_rpm']['cornering']:.2f}.
- **No shared position.** There is no GPS. By clock time, losses barely match between runs (r = {places['same_clock_r']:.2f}). Lined up by place they do (r = {places['repeatability_r']:.2f}).
- **Different question here.** This repository's first eight methods searched for repeated laps and never used the oil pressure channel.

This check is descriptive; the test of the braking effect is the one above.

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

## Claims that did not survive

- **"Keep coolant under 59 C to protect the inverter."** Wrong: one session hit the 60 C flag with coolant at 53-55 C.
- **"Each driver has a fingerprint."** Style is shared by runs driven close in time, and drivers are not logged.
- **"Slow runs left grip unused."** Speed alone produces that pattern.
- **"Cut fuel 6-7% across part throttle."** That would make 30-50% throttle lean.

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
