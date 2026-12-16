# Lap estimation experiments

> Telemetry experiments on two Formula SAE cars, a 2023 combustion car and a 2026 electric car, across 39 recordings with no GPS or lap times.

![2023 course map, colored by oil pressure loss](reports/figures/insight-oil-map.png)

Eight 2023 runs on one course, rebuilt without GPS from yaw rate and acceleration. Scale is approximate and the map may be mirrored.

![Oil pressure after the brakes go on](reports/figures/insight-oil-braking.png)

Above 5,000 rpm, oil pressure falls **1.9 bar per g of braking** (95% CI 1.6 to 2.2, 8 of 8 runs).

## What it is

Nine notebooks per car that look for repeated laps:

- **2023:** combustion car, AiM logger, 18 recordings, 33.7 minutes at 20 Hz.
- **2026:** electric car, CAN logger, 21 recordings, 19.8 minutes at 10 Hz.

## Findings

- **Braking drives the oil pressure loss.** Pressure falls 0.86 bar more after brake onset than at matched moments (difference in differences, 95% CI 0.53 to 1.19). Drivers lift as they brake, so part of that may be throttle.
- **The effect holds at the same place on course.** Place and run fixed effects give 2.1 bar per g with throttle held constant. Cornering shows no measurable loss.
- **Braking predicts unseen runs.** Adding it raises held-out R² from 0.35 to 0.63.
- **A 2023 lap is one whole run.** Runs take 67.5 to 88.8 s. No 2026 recording clearly shows laps.
- **Coasting marks lost time.** Sectors with 10 points more coasting run 7% slower.
- **2023 battery dips are gear shifts.** All 79 match a button press.
- **EV fault 4 is a high-current trip.** 11 of 30 pulls reaching 300 A tripped, 0 of 79 below.

Tests and limits: [car](reports/insights.md), [laps and methods](reports/findings.md).

## Immediate impact

1. **Inspect the 2023 oil level, baffle and pickup.**
2. **Correct the 37 degree logger angle** before using 2023 acceleration.
3. **Cap EV motor current just under 300 A** and see if fault 4 stops.
4. **Label laps by hand in the seven top-ranked recordings.**
5. **Keep simple baselines.** PCA and persistence beat the untuned autoencoder and GRU.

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
- [Method findings](reports/findings.md)

## Data contracts

2026 files carry their own timestamps. Five are copies filed under a second driver, so each counts once and its driver is unknown.

The 2023 `Time` column is blank, so elapsed time is `sample_index / 20`. Wheel speeds read zero and `VerticalAcc` has a large offset. Raw `InlineAcc` and `LateralAcc` mix braking with cornering; `lap_estimation/insights.py` corrects the logger angle.

The two cars are never pooled, and train, validation, and test split by recording.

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

Run notebooks from the repo root or their own folder. Notebook 9 reads saved artifacts and does not retrain.

## Evidence limit

No lap here is verified. The data has no GPS, start-line beacon, or official timing.
