# What the telemetry says about the cars

Five findings from 8 autocross runs (2023 combustion car) and 11 drive sessions (2026 EV). Lap detection is covered in [findings.md](findings.md).

| | Finding | Size | p after correction |
|---|---|---|---:|
| 1 | Oil pressure falls when the 2023 car brakes; no loss was found in cornering | 1.9 bar lost per g | 0.0344 |
| 2 | It happens at largely the same places from run to run | 34% of the loss on 9% of the course | 0.0011 |
| 3 | Runs lose time where the driver coasts | 7% slower per 10 points of coasting | 0.0013 |
| 4 | The 2 V battery dips are gear shifts | 79 of 79 dips | 0.0172 |
| 5 | EV fault 4 trips only near 300 A and above | 11 of 30 pulls, against 0 of 79 | 0.0005 |

## How it was solved

1. **Fix the sensors first.** The 2023 logger is turned 37 degrees in the car, so its raw "inline" acceleration mixes braking with cornering. Every 2023 result uses corrected axes.
2. **Write the test before looking.** Each question fixed one statistic, one null and one decision rule in advance. Findings 2 and 3 came from a second round that joined first-round results.
3. **Count runs, not samples.** Thousands of samples from one run are not independent. Tests shuffle or flip whole runs or sessions, or slide a run against itself, which keeps its natural rhythm.
4. **Try to break it.** A second analyst rebuilt each first-round result from the raw files and looked for another explanation. Most claims were narrowed. The five findings were then rebuilt once more, from raw files, for this report.
5. **Correct for all 22 questions, including failures.** Corrected p uses Benjamini-Hochberg; 17 of 22 stay below 0.05.

With 8 runs the smallest possible sign-flip p is 0.0078, so read effect sizes and intervals alongside p.

## 1. Oil pressure falls under braking

![Oil pressure in braking](figures/insight-oil-braking.png)

- **Found:** above 5,000 rpm, oil pressure drops 1.9 bar per g of braking (95% interval 1.6 to 2.2), in 8 of 8 runs. In a typical hard stop it falls to 1.3 bar where 3.1 is expected, 0.4 s after the brakes bite.
- **Held-out fit:** adding braking raises R² on a run left out of fitting from 0.35 (RPM and oil temperature) to 0.63, better in 8 of 8 runs. Against a tougher baseline that already has cornering and acceleration, it rises from 0.47 to 0.63. This is prediction, not proof of cause, and was computed after the braking result was known.
- **Matched event study:** after the brakes go on, pressure falls 0.86 bar more than at moments matched on RPM, cornering and oil temperature (95% interval 0.53 to 1.19), in 8 of 8 runs. Just before braking the two groups move together (-0.10 bar, -0.29 to 0.09). Without matching, pressure falls 1.13 bar, and brake times shifted at random give -0.17 to 0.17. 61 of 126 brake onsets had a close enough match.
- **Same place, different run:** with place and run fixed effects and throttle held constant, the run that brakes harder at a place loses more pressure there, 2.1 bar per g (1.6 to 2.7). Cornering harder goes with +0.11 bar per g (-0.07 to 0.30), where a loss would be negative.
- **Can this be called a cause?** The three designs agree, but this is driving data and no experiment was run. A causal reading assumes nothing else that affects oil pressure changes along with braking. Drivers lift and brake within about 0.2 s of each other, so the event study measures both together. These checks follow up the main test and are not counted as new ones.
- **Why it matters:** bearings see near-idle pressure at about 8,000 rpm. Check the fore-aft baffle, pickup position and oil level first. Make the low-pressure alarm depend on RPM.
- **How:** predict pressure from RPM and oil temperature, then fit what braking, cornering and acceleration each take away, run by run.
- **Ruled out as full explanation:** lifting off the throttle and falling revs. Pressing the pedal while parked leaves the reading unchanged, so crosstalk from the brake circuit is unlikely.
- **Limits:** the planned test was for cornering, and it failed; braking was a planned follow-up. A small cornering loss, up to about 0.2 bar per g, cannot be excluded: the intervals here allow less, but another reasonable choice of controls allowed that much. Oil surge fits the pattern but is not proven.

### Why this was missed before

![Why it was missed](figures/insight-oil-missed.png)

The [telemetry pipeline](https://github.com/cordialApple/tiger-racing-telemetry-pipeline) dashboard saw these pressure dips first, in the same recordings, but blamed cornering. Its recording 7 numbers reproduce exactly: 28 seconds of low oil at 8,000+ rpm, with 1-second peaks averaging 1.24 g lateral against 0.53 g for the session.

- **Wrong comparison.** The session average includes idling. Other 8,000+ rpm seconds in that recording average 1.17 g, so high lateral g marks hard driving, not low oil.
- **Sign dropped, sensor tilted.** The dashboard used absolute g, so braking and accelerating looked alike: raw inline peaks are 0.97 g in low-oil seconds and 0.93 g in others. Keeping the sign alone splits them, 0.72 against 0.30 g. Undoing the 37 degree turn as well widens the gap: across 7 recordings, low-oil seconds peak at 0.86 g of braking against 0.28 g; cornering is level at 1.01 against 1.05.
- **No shared position.** There is no GPS. By clock time, losses barely match between runs (r = 0.13). Lined up by place they do (r = 0.65).
- **Different question here.** This repository's first eight methods searched for repeated laps and never used the oil pressure channel.

This check is descriptive; the test of the braking effect is the one above.

## 2. It happens at the same places

![Where pressure is lost](figures/insight-oil-map.png)

- **Found:** one run's pressure loss along the course matches the other seven (r = 0.65; 95% of chance alignments stay under 0.09). About 8 short zones, 9% of the course, hold 34% of the loss.
- **Check on unseen runs:** zones picked from seven runs predict the eighth. Loss is 1.3 bar larger inside them (0.9 to 1.6), in 8 of 8 runs.
- **How:** line runs up by yaw rate, rebuild a course map without GPS, then slide each run around the course to see what chance gives.
- **Limits:** this locates finding 1; it is not a second cause. The number of zones depends on the cut-off, map scale is uncertain by about 15%, and the map may be mirrored.

## 3. Time is lost where the driver coasts

![Coasting](figures/insight-coasting.png)

- **Found:** when a run coasts 10 points more than its own norm in a sector, that sector takes 7% longer (3 to 11%; r = 0.48).
- **Why it matters:** no shared slow sector showed up, though that test was weak. Each run has its own weak sectors and coasting marks them, so coach from the run's own trace.
- **How:** split the course into 10 sectors, remove each run's pace and each sector's difficulty, then compare with all 40,320 ways of pairing runs.
- **Ruled out:** misplaced sector edges. Adding 0.5 s of edge error to unrelated runs gives r below 0.15 in 95% of trials.
- **Limits:** coasting may be a symptom of a mistake, not the cause. The link holds with 8, 13 and 20 sectors and for 7 of 8 choices of alignment reference. With four driving stints as the unit, p is 0.04, the lowest four stints allow. Total coasting does not predict total time.

## 4. Battery dips are gear shifts

![Battery dips](figures/insight-battery-dips.png)

- **Found:** 79 of 79 in-run dips deeper than 0.7 V fall within half a second of a press on one of two unlabelled channels, 89 points more than chance (78 to 100).
- **Why it matters:** the dips are not a random wiring fault. The channels also recover shift timing on a car whose gear sensor is dead.
- **How:** find dips and presses separately, then slide the dips around each run to measure chance overlap.
- **Limits:** this match was found after the planned test, which agreed but was weaker. It does not show that the battery or alternator is healthy. Confirm the two channels on the wiring diagram.

## 5. EV fault 4 is a high-current trip

![Fault trips](figures/insight-fault-trips.png)

- **Found:** 11 of 30 pulls that reached 300 A tripped, against 0 of 79 weaker hard pulls. Within a session, tripped pulls peaked 96 A higher (54 to 138).
- **Why it matters:** it is a load problem, with no clear sign of a low-voltage cause. Try a current cap just under 300 A and see if trips stop.
- **How:** collect every pull above 200 A, use only current logged before the fault, and shuffle the trip labels inside each session.
- **Limits:** only 11 trips, in 5 sessions, 4 of which allow a comparison. The true rate below 300 A could be up to 5%. The exact threshold is not resolved, and logging at 10 Hz misses short spikes.

## Useful numbers

- **Run times:** 67.5 s (run 7) to 88.8 s (run 18a), from launch to braking after the last corner. The longer aligned spans in findings.md include the cool-down. Treat gaps under about 1.5 s as ties; these are not official times.
- **Fuel map:** the engine runs 0.12 lambda rich at 5-20% throttle (0.10 to 0.14) and 0.06 rich at 20-30%, but is on target at 30-50% and at full throttle. Fix those cells, not the whole map. Exploratory, from one uncalibrated sensor.
- **EV pack:** battery plus wiring act like 0.31 ohm (0.29 to 0.33), which costs about 8 kW at 161 A.

## Every question asked

| Question | Car | Answer | p | p after correction |
|---|---|---|---:|---:|
| How much does car roll per g? | 2023 | About 0.75 deg per g | 0.000025 | 0.0005 |
| When does fault 4 trip? | 2026 | Only in pulls reaching about 300 A | 0.000050 | 0.0005 |
| Does each run carry its own style? | 2023 | Style follows session phase, not proven per driver | 0.000070 | 0.0005 |
| Is oil pressure lost at same places each run? | 2023 | Yes | 0.0002 | 0.0011 |
| Do runs lose time where they coast? | 2023 | Yes, as association | 0.0003 | 0.0013 |
| Do faster runs use more grip? | 2023 | Yes, but that is pace restated | 0.0011 | 0.0040 |
| Does pack resistance change over evening? | 2026 | First outing higher; no steady trend | 0.0033 | 0.0104 |
| Do faster runs use more throttle? | 2023 | Yes; driver or stint could explain it | 0.0043 | 0.0118 |
| Can oil temperature be reconstructed? | 2023 | Yes, to about 2 C; simple warm-up curve is enough | 0.0078 | 0.0172 |
| What causes 2 V battery dips? | 2023 | Shift-button presses | 0.0078 | 0.0172 |
| Can inverter temperature be tracked from current and coolant? | 2026 | Yes, to 1.5 C in unseen sessions; motor not shown | 0.0098 | 0.0196 |
| Are two unlabelled channels shift buttons? | 2023 | Yes; one is upshift, other probably downshift | 0.0121 | 0.0222 |
| Can each run's finish be located? | 2023 | Yes, within about 0.5 s | 0.0167 | 0.0283 |
| Does mixture shift when throttle opens? | 2023 | Yes, from too rich up to target | 0.0234 | 0.0344 |
| Does braking or cornering cost oil pressure? | 2023 | Braking yes, cornering no | 0.0234 | 0.0344 |
| Do faster runs spend longer at low oil pressure? | 2023 | Suggestive only | 0.0279 | 0.0384 |
| Does rebuilt speed make a better map? | 2023 | No better than one constant speed | 0.0363 | 0.0470 |
| Can gear be inferred from RPM? | 2023 | Not shown | 0.0859 | 0.1050 |
| Did EV lose acceleration over evening? | 2026 | Not shown; test weak | 0.0915 | 0.1059 |
| Do faster runs shift more? | 2023 | Not shown | 0.1250 | 0.1375 |
| Does current predict acceleration? | 2026 | Not shown | 0.3490 | 0.3656 |
| Is one sector where everyone loses time? | 2023 | Not shown; one bad corner could be missed | 0.3840 | 0.3840 |

p-values for the five findings are recomputed from raw data by `tools/build_insights.py`. The rest are recorded from the exploration, using the larger of the analyst's and checker's value.

## Claims that did not survive

- **"Keep coolant under 59 C to protect the inverter."** Wrong: one session hit the 60 C flag with coolant at 53-55 C.
- **"Each driver has a fingerprint."** Style is shared by runs driven close in time, and drivers are not logged.
- **"Slow runs left grip unused."** Speed alone produces that pattern.
- **"Cut fuel 6-7% across part throttle."** That would make 30-50% throttle lean.

## What limits all of this

One course, one day and about four driving stints in 2023; one evening in 2026. Drivers are unknown. Logging wheel speed, GPS, gear, driver name and EV throttle and brake would settle most open questions.

Rebuild with `.venv/Scripts/python.exe tools/build_insights.py`.
