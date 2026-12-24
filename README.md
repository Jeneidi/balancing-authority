# Forecasting hourly electricity demand

Grid operators need to know how much power to schedule. This Python pipeline trains and scores a 24-hour-ahead demand model for each of three U.S. grids.
In January through June 2026, it beat copying last week's demand on all three. Mean absolute percentage error averaged **4.99% versus 12.47%** across grids.
All three operators did better, averaging **3.35%**. This historical test cannot match their exact forecast times or inputs.

[Explore the hourly results](https://balancing-authority.mjeneidi.com) · [Inspect the saved predictions](site/data/results.json)

## Results

| Grid | Scored hours | Model MAPE | Operator MAPE | Last week MAPE | Days beating operator | Interval coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FPL | 4,342 | 5.28% | 3.23% | 10.97% | 25.41% | 90.53% |
| DUK | 4,320 | 5.05% | 4.42% | 13.40% | 25.41% | 87.71% |
| TVA | 4,344 | 4.63% | 2.39% | 13.03% | 14.36% | 87.62% |

Each hour counts equally within a grid. The headline gives each grid equal weight. Lower MAPE is better. A daily win requires lower MAPE than the operator on that UTC day's scored hours. Partial days count once.

The test covers 181 UTC days. All three forecasts use the same scoring hours within each grid. The pipeline excludes missing or nonpositive operator forecasts from every score. Duke Energy Carolinas (DUK) reported 24 zeros on February 11 and 12 UTC. Florida Power & Light (FPL) had two blanks. Tennessee Valley Authority (TVA) had neither. The saved JSON lists each exclusion and keeps the weekly baseline beside each prediction.

## How it works

1. Download five [EIA-930 balance files](https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/) and [Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api) temperatures for one location per grid. Use EIA's adjusted demand when available. For example, on December 18, 2024, TVA's raw 9,971,121 MW becomes 16,915 MW.
2. Match demand exactly 48 and 168 hours earlier by UTC timestamp. Add local calendar features and the archived 24-hour temperature forecast for each hour. The operator forecast is used only for scoring.
3. Fit one LightGBM model per grid on complete rows from January 2024 through June 28, 2025. Validate from July 1 through December 29, 2025. Two days separate each window so the last labels precede the next forecast cutoff. Test from January 1 through June 30, 2026.
4. Add the 5th and 95th percentiles of validation errors (actual minus predicted) to each prediction. Coverage measures how often demand fell inside this range. The target is 90%. A separate 95% interval for mean daily MAPE uses 1,000 seeded resamples of UTC days.

## Limits

This is one six-month backtest. The model forecasts each hour separately. [EIA](https://www.eia.gov/electricity/930-content/about.html) can revise demand, and the archives do not establish when each input became public. The tests check lag values, split boundaries, paired scores and coverage. They cannot verify live accuracy or a common issue time with operators. The daily bootstrap treats days as independent and does not test the difference between forecasts.

## Run locally

The tests use saved results and synthetic inputs. They need no downloads after setup. The chart test uses Node's built-in test runner.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
node --test tests/chart.test.js
```

To rebuild the results and serve the demo, run the following from the repository root. The download script caches raw inputs outside version control. New data revisions can change the scores.

```bash
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/run_experiment.py
cd site && python3 -m http.server 8000 --bind 127.0.0.1
```

Data from the U.S. Energy Information Administration and [Open-Meteo](https://open-meteo.com/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
