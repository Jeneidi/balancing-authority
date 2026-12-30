"""Run the rolling test and write site/data/results.json.

Each month's model outputs are saved in data/cache, so a stopped run can resume. Delete that
folder after changing the models or the inputs.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Worker processes read this too. The noise is a known Apple matrix-library quirk and the networks' fixed 15 passes.
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning)

from data import load_table  # noqa: E402
from grids import GRIDS, HEADLINE, NOT_A_FORECAST  # noqa: E402
from model import (OWN, WITH_OPERATOR, forecasts, mix, paired_interval, percent_errors, predict_months,  # noqa: E402
                   scored_hours, version_1)

RAW, CACHE, OUTPUT = ROOT / "data" / "raw", ROOT / "data" / "cache", ROOT / "site" / "data" / "results.json"
WARM_UP, LAST_MONTH = "2025-03-01", "2026-12-01"
TEST = ("2026-07-01", "2026-12-27")
DEVELOPMENT = ("2025-07-01", "2026-06-29")
FORECASTS = ["combined", "own", "one_ridge", "operator_fixed", "operator", "version_1", "last_week"]
PAIRS = [("combined", "operator"), ("combined", "operator_fixed"), ("combined", "one_ridge"), ("own", "operator"),
         ("own", "version_1"), ("combined", "version_1")]


def outputs(table: pd.DataFrame) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    parts = []
    for month in pd.date_range(WARM_UP, LAST_MONTH, freq="MS"):
        saved = CACHE / f"outputs_{month:%Y_%m}.csv.gz"
        if not saved.exists():
            part = predict_months(table, month, month)
            pd.concat([table.loc[part.index, ["grid", "time"]], part], axis=1).to_csv(saved, index=False)
            print(f"{month:%Y-%m} done", flush=True)
        parts.append(pd.read_csv(saved, parse_dates=["time"]))
    keys = table[["grid", "time"]].reset_index()
    return keys.merge(pd.concat(parts), on=["grid", "time"]).set_index("index").drop(columns=["grid", "time"])


def period(table: pd.DataFrame, first: str, last: str) -> dict:
    rows = table[(table.day >= first) & (table.day <= last)]
    scored = scored_hours(rows, FORECASTS)
    errors = percent_errors(rows[scored], FORECASTS).assign(grid=rows.grid, day=rows.day)
    by_grid = errors.groupby("grid")[FORECASTS].mean()
    inside = {name: (rows.actual.between(rows[f"{name}_low"], rows[f"{name}_high"]))[scored].groupby(rows.grid).mean() * 100
              for name in ("combined", "own")}
    half = ((rows.combined_high - rows.combined_low) / 2 / rows.combined * 100)[scored].groupby(rows.grid).mean()
    daily = errors.groupby(["grid", "day"])[["combined", "operator"]].mean()
    wins = (daily.combined < daily.operator).groupby("grid").mean() * 100
    grids = {grid: {"hours": int(scored[rows.grid == grid].sum()), "left_out": int((~scored[rows.grid == grid]).sum()),
                    **by_grid.loc[grid].to_dict(), "coverage": inside["combined"][grid], "own_coverage": inside["own"][grid],
                    "range_half_width": half[grid], "days_won": wins[grid]} for grid in GRIDS}
    head = list(HEADLINE)
    return {
        "first": first, "last": last, "grids": grids,
        "headline": {**by_grid.loc[head].mean().to_dict(), "coverage": float(inside["combined"][head].mean()),
                     "own_coverage": float(inside["own"][head].mean()), "days_won": float(wins[head].mean())},
        "first_three": by_grid.loc[["FPL", "DUK", "TVA"]].mean().to_dict(),
        "pairs": {f"{new} minus {old}": paired_interval(errors, new, old, head) for new, old in PAIRS},
        "pairs_first_three": {f"{new} minus {old}": paired_interval(errors, new, old, ["FPL", "DUK", "TVA"]) for new, old in PAIRS},
        "months": errors[errors.grid.isin(head)].groupby([errors.day.dt.strftime("%Y-%m"), "grid"])[["combined", "own", "operator"]]
                  .mean().groupby(level=0).mean().to_dict("index"),
    }


def removals(table: pd.DataFrame, out: pd.DataFrame, first: str, last: str) -> dict:
    """Take one part out of the full method and score again. Positive means the part helped."""
    variants = {
        "the operator's forecast": OWN,
        "the two linear models": [n for n in WITH_OPERATOR + OWN if not n.endswith("linear")],
        "the two neural networks": [n for n in WITH_OPERATOR + OWN if not n.endswith("network")],
        "the two tree models": [n for n in WITH_OPERATOR + OWN if not n.endswith("trees")],
        "the three models without operator input": WITH_OPERATOR,
        "trust by recent error (plain average instead)": None,
    }
    rows = table.loc[out.index]
    result = {}
    for name, columns in variants.items():
        parts = []
        for _, part in rows.groupby("grid", sort=False):
            o = out.loc[part.index]
            value = o.mean(axis=1) if columns is None else mix(part, o, tuple(columns)).fillna(mix(part, o, OWN))
            parts.append(part.level * np.exp(value))
        test = rows.assign(without=pd.concat(parts))
        test = test[(test.day >= first) & (test.day <= last)]
        ok = scored_hours(test, ["without", *FORECASTS])
        errors = percent_errors(test[ok], ["without", "combined"]).assign(grid=test.grid, day=test.day)
        result[name] = paired_interval(errors, "without", "combined", list(HEADLINE))
    return result


def series(table: pd.DataFrame, first: str, last: str) -> dict:
    """Whole megawatts, one list per column, so the page stays small."""
    rows = table[(table.day >= first) & (table.day <= last)]
    names = ["actual", "operator", "combined", "combined_low", "combined_high", "own", "own_low", "own_high", "operator_fixed",
             "one_ridge", "version_1", "last_week"]
    result = {}
    for grid, part in rows.groupby("grid", sort=False):
        columns = {name: [None if not np.isfinite(v) else round(v) for v in part[name]] for name in names}
        result[grid] = {"start": part.time.iloc[0].strftime("%Y-%m-%dT%H:%M:%SZ"), "hours_in_day": part.groupby(part.day.dt.strftime("%Y-%m-%d")).size().to_dict(),
                        **columns}
    return result


def main() -> None:
    table = load_table(RAW)
    out = outputs(table)
    table = table.join(forecasts(table, out)[["own", "own_low", "own_high", "combined", "combined_low", "combined_high",
                                              "operator_fixed", "one_ridge"]])
    # Version 1 kept its own recipe: train, then a six-month validation block, then the test.
    table["version_1"] = np.nan
    for train_end, validation_end in (("2025-01-01", "2025-07-01"), ("2026-01-01", "2026-07-01")):
        for _, rows in table.groupby("grid", sort=False):
            prediction = version_1(rows, train_end, validation_end)
            table.loc[prediction.index, "version_1"] = prediction
    payload = {
        "sources": {"eia": "https://www.eia.gov/electricity/gridmonitor/", "weather": "https://open-meteo.com/en/docs/previous-runs-api"},
        "names": {grid: value[0] for grid, value in GRIDS.items()}, "headline_grids": list(HEADLINE),
        "left_out_of_headline": NOT_A_FORECAST,
        "test": period(table, *TEST), "development": period(table, *DEVELOPMENT),
        "removed": {"test": removals(table, out, *TEST), "development": removals(table, out, *DEVELOPMENT)},
        "series": series(table, *TEST),
    }
    temporary = OUTPUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(OUTPUT)
    for name in ("development", "test"):
        print(name, json.dumps({k: payload[name][k] for k in ("headline", "first_three", "pairs", "pairs_first_three")}, indent=1))
        print(pd.DataFrame(payload[name]["grids"]).T.round(2).to_string())
        print(pd.DataFrame(payload["removed"][name]).T.round(3).to_string())


if __name__ == "__main__":
    main()
