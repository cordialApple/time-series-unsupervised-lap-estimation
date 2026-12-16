# Lap estimation experiments

> Formula SAE telemetry from two cars: 53.5 logged minutes across 39 recordings. Searching it for laps led to a repeatable fault: the 2023 engine loses oil pressure when the car brakes, at largely the same places on the course from run to run.

## Braking starves the engine of oil

![Oil pressure in braking](reports/figures/insight-oil-braking.png)

Above 5,000 rpm, oil pressure drops **1.9 bar per g of braking** (95% interval 1.6 to 2.2), in 8 of 8 runs. In a typical hard stop it falls to 1.3 bar where 3.1 is expected, with the engine still near 8,000 rpm. Cornering shows no measurable loss. Check the fore-aft baffle, pickup position and oil level first. Oil surge fits the pattern but is not proven.

![Where pressure is lost](reports/figures/insight-oil-map.png)

The car had no GPS, so this map is rebuilt from yaw rate and acceleration. Eight short zones, 9% of the course, hold 34% of the pressure loss. One run's loss pattern matches the other seven (r = 0.65; 95% of chance alignments stay under 0.09). Scale is a rough estimate, and the map may be mirrored.

## Why this was missed before

![Why it was missed](reports/figures/insight-oil-missed.png)

An earlier [telemetry dashboard](https://github.com/cordialApple/tiger-racing-telemetry-pipeline) saw the same pressure dips in the same recordings, but blamed cornering. Two mistakes there hid the cause, and two gaps kept it from being found elsewhere:

1. **Wrong comparison.** In recording 7, lateral g in low-oil seconds peaked at 1.24 g on average, against 0.53 g for the whole session, which includes idling. Other seconds above 8,000 rpm peaked at 1.17 g. High lateral g marks hard driving, not low oil.
2. **Sign dropped, sensor tilted.** The dashboard used absolute g, so braking and accelerating looked alike. The logger also sits turned 37 degrees in the car, which mixes braking with cornering. With both fixed, across seven recordings, braking peaks at 0.86 g in low-oil seconds against 0.28 g in others, while cornering is level (chart above).
3. **No shared position.** There is no GPS. By clock time, runs barely agree on where pressure drops (r = 0.13). Lined up by place, they do (r = 0.65).
4. **Different question here.** This repository's first eight methods looked for repeated laps and never used the oil pressure channel.

## Other findings

| Finding | Evidence |
|---|---|
| Runs lose time where the driver coasts | 10 points more coasting goes with a 7% slower sector; association, not proven cause |
| The 2 V battery dips are gear shifts | 79 of 79 dips match a button press |
| EV fault 4 is a high-current trip | 11 of 30 pulls reaching 300 A tripped, against 0 of 79 below |

All five findings stay below 0.05 after false-discovery-rate correction for all 22 questions asked. Oil under braking is closest to the line (0.034), limited by having only eight runs. [reports/insights.md](reports/insights.md) has tests, limits and the claims that failed.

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

Eight methods run independently: signal processing, DTW, correlation, learned embeddings, autoencoders, contrastive learning, sequence models, and unsupervised clustering. Ninth notebook compares methods and builds family-aware fusion.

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

The physics detector's block-shuffle null is optimistic: it flags 20–32% of unrelated real segments at a nominal 5%, so its p-values are upper bounds on evidence. Methods 1-8 carry no null calibration, use one fixed recording split with two to five held-out recordings per cohort, and never use the validation split for selection.

Interpolation never extrapolates or creates higher-frequency information. RPM integration gives shaft revolutions, which are proportional to distance under fixed gearing; the scale is unknown without gear ratio and tire radius, and wheel slip is ignored. Electrical integration is an energy proxy. Yaw and acceleration integrals are drift-prone relative-motion proxies.
