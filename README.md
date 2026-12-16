# Lap estimation experiments

> Reproducible telemetry experiments on two Formula SAE cars: 53.5 logged minutes across 39 recordings, with no GPS and no lap truth. Aligning eight 2023 runs to one course exposed a repeatable fault: the engine loses oil pressure when the car brakes, at largely the same places from run to run.

## Key finding: oil pressure falls under braking

![Oil pressure in braking](reports/figures/insight-oil-braking.png)

Above 5,000 rpm, oil pressure falls **1.9 bar per g of braking** (95% CI 1.6 to 2.2, 8 of 8 runs). A typical hard stop bottoms out at 1.3 bar against 3.1 expected, with the engine still near 8,000 rpm. Cornering shows no pressure loss.

![Where pressure is lost](reports/figures/insight-oil-map.png)

The course map is reconstructed from yaw rate and acceleration. Eight short zones, 9% of the course, hold 34% of the pressure loss. One run's loss profile matches the other seven at `r = 0.65`, against a permutation null whose 95th percentile is 0.09. Scale is a rough estimate, and the map may be mirrored.

Bottom line: check oil level, the fore-aft baffle and pickup position first. Oil moving away from the pickup is the likely mechanism and is untested.

## Causal evidence

This is observational data, so two comparison designs with different weak points test the same claim, and a held-out prediction check guards against overfitting. The run is the unit of analysis, never the sample.

| Design | Controls for | Result |
|---|---|---|
| **Matched event study** (difference in differences) | RPM, cornering, oil temperature | Pressure falls 0.86 bar more after brake onset than at matched moments (95% CI 0.53 to 1.19), 8 of 8 runs. 61 of 126 onsets had a close match |
| **Place and run fixed effects** | course layout, run baseline, throttle | Braking harder at the same place costs 2.1 bar per g (1.6 to 2.7). Cornering costs nothing measurable (-0.11 bar per g, -0.30 to 0.07, positive is a loss) |
| **Leave-one-run-out prediction** | overfitting | Adding braking raises held-out R² from 0.35 to 0.63, better in 8 of 8 runs. With cornering and acceleration already in the model, it still rises from 0.47 |

Two falsification checks pass. Treated and matched moments move together before the brakes go on, and placebo onsets at random times show no drop.

**Identification limit.** A causal reading assumes nothing else that affects oil pressure changes along with braking. Throttle does: drivers lift and brake within about 0.2 s of each other, so the event study estimates both together. The fixed-effects model adjusts for throttle and still finds the loss, but only a controlled test separates them fully.

## Why an earlier analysis blamed cornering

![Why it was missed](reports/figures/insight-oil-missed.png)

The first version of my [telemetry dashboard](https://github.com/cordialApple/tiger-racing-telemetry-pipeline) flagged the same pressure dips in the same recordings and blamed cornering.

1. **Confounding by driving intensity.** In recording 7, lateral g peaked at 1.24 g on average in low-oil seconds, against 0.53 g for the whole session. That baseline includes idling. A matched control group, other seconds above 8,000 rpm, peaks at 1.17 g, and the contrast disappears.
2. **Measurement error.** The dashboard used absolute g, which merges braking with acceleration. The logger is also turned 37 degrees in the car, which mixes braking with cornering. With both corrected, across seven recordings, braking peaks at 0.86 g in low-oil seconds against 0.28 g in controls, while cornering stays level.
3. **No common index.** Indexed by clock time, loss profiles barely agree between runs (`r = 0.13`). Indexed by place on course, they do (`r = 0.65`).
4. **Feature selection.** The eight methods in this repository target lap recurrence and never used the oil pressure channel.

## Other findings

| Finding | Evidence |
|---|---|
| Runs lose time where the driver coasts | 10 points more coasting goes with a 7% slower sector. Association only |
| The 2 V battery dips are gear shifts | 79 of 79 dips match a button press |
| EV fault 4 is a high-current trip | 11 of 30 pulls reaching 300 A tripped, 0 of 79 below |

All five findings stay below 0.05 after false-discovery-rate correction over 22 questions. Oil under braking sits closest to the line (0.034): eight runs cannot give a p below 0.0078, and that is tripled because three loads were tested. [reports/insights.md](reports/insights.md) has every test, its limits, and the claims that failed.

## Lap findings

No method found back-to-back laps inside a recording, and no lap is checked against timing truth.

### 2023

Eight driving runs trace one course, so the lap is the run itself: 67.5 to 88.8 s from launch to finish braking. All 28 run pairs beat a shuffled-run null (median yaw-rate correlation 0.83; the null peaks at 0.47). Knowing the runs share one course is what made the oil map possible.

![2023 course runs](reports/figures/2023-course-runs.png)

### 2026

Recordings are too short and too thin in channels to tell. Motor speed seems to recur in one of eight driving recordings by distance and three of nine by time, but the same test also flags 25% and 20% of unrelated segments. See the [null calibration](reports/figures/physics-null-calibration.png).

## Immediate impact

1. **Inspect 2023 oil pickup and baffling.** Make the low-pressure alarm depend on RPM.
2. **Correct the logger angle before using 2023 acceleration.** Raw axes mix braking with cornering.
3. **Cap EV current just under 300 A as a test** and see if fault 4 stops.
4. **Label seven top-ranked recordings next** if lap truth is needed. The ranking is a priority order, not a detection count.
5. **Keep simple baselines.** The untuned autoencoder loses to PCA, and the untuned GRU loses to persistence on both cohorts.

Method-level evidence, including failed models and cluster checks, is in [reports/findings.md](reports/findings.md).

## What it is

Two separate nine-notebook studies of recurrence and segmentation in Formula SAE telemetry:

- **2026 EV drive day:** 26 source paths, 21 unique SHA256 recordings, 19.8 logged minutes at 10 Hz.
- **2023 AiM event:** 18 unique recordings, 33.7 logged minutes at 20 Hz.

Eight methods run independently: signal processing, DTW, correlation, learned embeddings, autoencoders, contrastive learning, sequence models, and unsupervised clustering. The ninth notebook compares the methods and fuses their scores by method family.

Start with [reports/README.md](reports/README.md) for visual summaries, then [reports/findings.md](reports/findings.md) for evidence, interpretation, action, and source separation.

## Notebook order

1. Signal processing
2. Dynamic Time Warping
3. Correlation and cross-correlation
4. Learned embeddings
5. Autoencoders
6. Contrastive learning
7. Sequence models
8. Unsupervised learning
9. Aggregate comparison and fusion report

## Architecture

```text
2023_drive_data/*.csv         2026_drive_data/**/*.csv
    │                                  │
    └──────────────┬───────────────────┘
                   ▼
          dataset-specific adapters
        recorded 10 Hz | inferred 20 Hz
                   │
                   ▼
       profile → validate → split by recording
                   │
                   ▼
       eight independent experiment runners
                   │
                   ▼
        CSV/JSON/NPY artifacts + PNG diagnostics
                   │
                   ▼
      pairplots → family fusion → report builder
                   │
                   ▼
         reports/README.md + findings.json
```

## Project structure

```text
2023_drive_data/              raw 2023 AiM exports
2026_drive_data/              raw 2026 CAN exports
lap_estimation/               adapters, experiments, integration, plots, reports
notebooks/aim_2023/           nine executed 2023 notebooks
notebooks/drive_day_2026/     nine executed 2026 notebooks
artifacts/<cohort>/<method>/  metrics, predictions, models, diagnostic PNGs
reports/                      curated findings, profiles, shareable figures
tests/                        data, method, notebook, plotting, reporting contracts
tools/build_notebooks.py      deterministic notebook generator
tools/build_physics_laps.py   null-calibrated distance and heading lap detector
tools/build_reports.py        deterministic findings generator
tools/build_insights.py       car findings, oil charts and corrected p-values
```

## Reports

- [Report index](reports/README.md)
- [Car insights](reports/insights.md)
- [Actionable findings](reports/findings.md)
- [Machine-readable findings](reports/findings.json)
- [2026 cohort profile](reports/profile-2026.md)
- [2023 cohort profile](reports/profile-2023.md)
- [2026 executed comparison](notebooks/drive_day_2026/09_comparison_report.ipynb)
- [2023 executed comparison](notebooks/aim_2023/09_comparison_report.ipynb)

## Data contracts

2026 source timestamps remain unchanged and provide elapsed time directly. Five duplicate files across driver folders remain one recording with multiple aliases; driver attribution stays ambiguous.

2023 source `Time` fields are blank. Adapter validates metadata, units, row width, sample rate, and declared duration, then generates `elapsed_s = sample_index / 20` in memory. Raw CSVs stay unchanged. Wheel-speed channels are constant zero; `VerticalAcc` carries a large uncorrected offset. The logger is turned about 37 degrees, so raw `InlineAcc` and `LateralAcc` each mix braking with cornering; only `lap_estimation/insights.py` corrects this.

Cohorts never pool observations or raw scores. Recording-level splits prevent overlapping windows from leaking across train, validation, and test.

## Run

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tools\build_notebooks.py
.venv\Scripts\python.exe tools\build_physics_laps.py
.venv\Scripts\python.exe tools\build_reports.py
.venv\Scripts\python.exe tools\build_insights.py
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run generated notebooks from repository root or either cohort notebook folder. Notebook 9 reads completed artifacts without retraining.

## Evidence limit

No independent lap boundaries, start-line beacon, GPS position, or official timing truth exist. Outputs are ranked review candidates, representation diagnostics, and unvalidated clusters. None are verified laps.

The physics detector's block-shuffle null is optimistic: it flags 20 to 32% of unrelated real segments at a nominal 5%, so its p-values are too small and overstate the evidence. Methods 1-8 carry no null calibration, use one fixed recording split with two to five held-out recordings per cohort, and never use the validation split for selection.

Interpolation never extrapolates or creates higher-frequency information. RPM integration gives shaft revolutions, which are proportional to distance under fixed gearing; the scale is unknown without gear ratio and tire radius, and wheel slip is ignored. Electrical integration is an energy proxy. Yaw and acceleration integrals are drift-prone relative-motion proxies.
