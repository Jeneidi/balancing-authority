# Forecasting tomorrow's electricity demand

This project forecasts the next day's electricity demand, hour by hour, for US power grids.
It takes the grid operator's own day-ahead forecast and corrects it. On eight grids from July 1 to December 27, 2026, the average error was
**1.74%, against 2.59% for the operators' forecasts as published and 1.99% after removing their usual error**.
That second rival is one line of code, and it already gets about 70% of the gain. A single ridge regression with our inputs gets 1.82%.

Without seeing the operator's forecast, the project averaged 2.44%. That beats the operators on 2 of 8 grids (PJM and MISO) and loses to them on
the other six. It also loses to the 1.99% rival.

[Explore the hourly results](https://balancing-authority.mjeneidi.com) · [Saved predictions](site/data/results.json) · [Plan written before the test](PLAN.md)

## Results

Average percentage error (MAPE) on the final test, with equal weight per grid. Lower is better.

| Forecast | Error | What it is |
| --- | ---: | --- |
| **Combined** | **1.74%** | This project, reading the operator's forecast |
| One ridge regression | 1.82% | A single simple model with the same inputs |
| Operator, usual error removed | 1.99% | The best one-line rival: subtract the average miss at that hour over the last 28 days |
| **Own** | **2.44%** | This project, without the operator's forecast |
| Operator, as published | 2.59% | What the grid operator reported to the government |
| Version 1 of this project | 4.65% | Nine inputs, one model, on the same hours |
| Copy last week | 8.78% | Same hour, seven days earlier |

Differences in percentage points, with 95% ranges from redrawing whole weeks:

- Combined against the operators: -0.85 (-0.91 to -0.79). It is better on all eight grids and closer on 76% of days.
- Combined against the best one-line rival: -0.25 (-0.30 to -0.20).
- Combined against one ridge regression: -0.08 (-0.09 to -0.06). Most of the gain is available from a simple model.
- Own against the operators: -0.15 (-0.29 to -0.02). The average win comes only from PJM and MISO.
  On the three grids version 1 covered (FPL, DUK, TVA) it still loses to them, 2.80% to 2.66%.

| Grid | Name | Combined | Own | Operator, usual error removed | Operator | Hours inside the 90% range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PJM | PJM Interconnection | 1.53% | 1.83% | 2.01% | 3.51% | 89.5% |
| MISO | Midcontinent ISO | 1.12% | 1.53% | 1.30% | 2.32% | 90.6% |
| ERCO | ERCOT, Texas | 1.28% | 1.69% | 1.37% | 1.36% | 90.1% |
| TVA | Tennessee Valley Authority | 1.91% | 2.31% | 2.26% | 2.30% | 90.0% |
| NYIS | New York ISO | 1.71% | 2.60% | 1.81% | 2.51% | 91.3% |
| FPL | Florida Power & Light | 2.39% | 3.33% | 2.55% | 3.06% | 89.9% |
| ISNE | ISO New England | 1.66% | 3.47% | 2.06% | 3.08% | 89.7% |
| DUK | Duke Energy Carolinas | 2.36% | 2.76% | 2.59% | 2.60% | 90.1% |
| SWPP | Southwest Power Pool | 1.89% | 1.94% | 4.96% | 7.80% | 88.4% |
| CISO | California ISO | 2.39% | 2.62% | 3.39% | 8.58% | 89.7% |
| SOCO | Southern Company | 0.51% | 2.28% | 0.57% | 1.45% | 88.4% |

SWPP, CISO and SOCO are not in the averages. For SWPP and CISO, the published number is about 10% away from demand all year. It does not
look like a comparable day-ahead forecast, and it is easy to beat.
For SOCO, it follows real demand to within 0.3% after removing a fixed offset, so it was probably filled in afterwards.
Those gaps are from the development year. All three grids were set aside then, before the test.

## How it works

1. **Fix the time.** We forecast all 24 hours of the next day. Our inputs stop at 10:00 local time the day before: demand up to 08:00, and weather forecasts
   made 48 hours before the hour they describe. A test changes all demand after that time and checks that no input moves. The combined forecast also needs
   the operator's forecast, so it can only be made once that exists.
2. **Collect.** Hourly demand from [EIA-930](https://www.eia.gov/electricity/gridmonitor/) and archived forecasts from three weather models
   ([Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api)) for 55 cities.
3. **Learn.** Six models per grid: a ridge regression for each hour of the day, a small neural network and boosted trees, each with and without the operator's
   number. All are refitted every month on days already over.
4. **Mix.** Models with small errors in recent days get more weight. This matters when an operator's forecast goes wrong for a while.
5. **Give a range.** The 90% range comes from the last 60 days of errors and adapts when it misses too often. It held 90.2% of the time.

What each part is worth, measured by taking it out of the full method on the final test (added error, percentage points):
operator's forecast +0.70 (+0.59 to +0.80), trust by recent error +0.17 (+0.12 to +0.22),
trees +0.04 (+0.02 to +0.05), linear models +0.03 (+0.01 to +0.04), networks +0.03 (+0.01 to +0.04).
Dropping the three models that ignore the operator changed nothing clear: +0.01 (-0.00 to +0.01).

## Limits

- We do not know what time each operator made its forecast. If it was after 10:00, the combined forecast could not have been made at 10:00 either.
  EIA posts the operators' numbers for the public only on the morning of the target day.
- Part of the operators' usual error may be a difference in what they count as demand, not a forecasting mistake. That is why the 1.99% rival matters.
- EIA keeps corrected records, not the first reports. Demand for January to June 2026 did not change between two downloads in October and December, but earlier
  corrections cannot be seen.
- Hours with no operator number, or one more than 50% away from demand, are left out for every forecast. That helps the operators.
- The method was chosen on data before July 2026. In the test, models were refitted each month, so December's model had learned from November.
- Six months and eight grids. This is a replay of saved data, not a live service.

## Run it

The tests use saved results and made-up inputs, so they need no downloads.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
node --test tests/chart.test.js
```

To rebuild everything from public data (about 600 MB, no key needed) and open the page:

```bash
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/run_experiment.py
cd site && python3 -m http.server 8000 --bind 127.0.0.1
```

The rebuild trains about 1,500 models. It takes around an hour on a busy laptop and can be stopped and resumed.

Demand data: U.S. Energy Information Administration (public domain). Weather: [Open-Meteo](https://open-meteo.com/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
