"""Train, mix and score the forecasts. Everything is refitted monthly on days already over."""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")  # One thread per job: the jobs themselves run side by side.

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

TRAIN_START = pd.Timestamp("2021-05-01")
NOT_INPUTS = {"grid", "time", "actual", "label", "operator", "day", "issue", "last_known", "level", "holiday", "last_week"}
OWN = ("own_linear", "own_network", "own_trees")
WITH_OPERATOR = ("operator_linear", "operator_network", "operator_trees")
MIX_POWER, MIX_HALFLIFE = 10, 10  # days; chosen on July 2024 to June 2026
RANGE_DAYS, RANGE_STEP, MISS_RATE = 60, 0.03, 0.10


def finite(values: pd.Series) -> pd.Series:
    return values.replace([np.inf, -np.inf], np.nan)


def target(table: pd.DataFrame) -> pd.Series:
    """Demand as a log ratio to last week's level, so growth does not break the model."""
    ratio = np.log(table.label / table.level)
    return ratio.where(ratio.abs() < 1.5)


def input_names(table: pd.DataFrame, operator: bool) -> list[str]:
    return [name for name in table if name not in NOT_INPUTS and not name.startswith("v1_") and (operator or not name.startswith("operator_"))]


def linear_inputs(d: pd.DataFrame, operator: bool) -> pd.DataFrame:
    x = pd.DataFrame(index=d.index)
    for name in ("lag_48", "lag_72", "lag_168", "lag_336", "same_hour_week", "mean_3", "mean_24", "mean_72", "mean_672"):
        x[name] = np.log(d[name])
    x["lag_24"] = np.log(d.lag_24).where(d.lag_24.notna(), x.lag_48)
    for name in ("morning_vs_day", "morning_vs_week", "cooling", "heating", "cooling_mean_24", "heating_mean_24",
                 "cooling_level", "heating_level", "cooling_morning", "heating_morning", "dew_point_2m", "wind_speed_10m",
                 "shortwave_radiation", "holiday_size", "holiday_size_-1", "holiday_size_1", "holiday_size_2",
                 "holiday_size_7", "year_sin", "year_cos", "trend", "temperature_2m", "temperature_mean_48",
                 "temperature_lag_3", "temperature_lag_48", "temperature_lag_168", "temperature_day_max",
                 "temperature_day_min"):
        x[name] = d[name]
    for knot in (0, 5, 10, 20, 24, 28):
        x[f"above_{knot}"] = np.maximum(d.temperature_2m - knot, 0)
    x["cooling_squared"], x["heating_squared"] = d.cooling**2, d.heating**2
    x["humid_heat"] = d.cooling * d.dew_point_2m.clip(lower=10).fillna(15)
    for day in range(7):
        today = (d.weekday == day).astype(float)
        x[f"day_{day}"], x[f"day_{day}_lag"], x[f"day_{day}_holiday"] = today, today * x.lag_48, today * d.holiday_size
    if operator:
        for name in input_names(d, True):
            if name.startswith("operator_"):
                x[name] = finite(d[name])
        x["operator_fixed_month"] = x.operator_ratio + d.operator_error_month.fillna(0)
        x["operator_fixed_week"] = x.operator_ratio + d.operator_error_week.fillna(0)
    return x


def scaled(train: pd.DataFrame, test: pd.DataFrame, limit: float) -> tuple[np.ndarray, np.ndarray]:
    mean, spread = train.mean(), train.std() + 1e-6
    return tuple(((x - mean) / spread).fillna(0).clip(-limit, limit).to_numpy() for x in (train, test))


def age(train: pd.DataFrame) -> np.ndarray:
    return (train.day.max() - train.day).dt.days.to_numpy()


def linear(train, y, test, operator):
    """One ridge regression per hour of the day; the hours on each side count a little."""
    a, b = scaled(linear_inputs(train, operator), linear_inputs(test, operator), 6)
    weight = 0.5 ** (age(train) / 365)
    result = np.full(len(test), np.nan)
    for hour in range(24):
        gap = (train.hour.to_numpy() - hour) % 24
        near = np.isin(gap, (0, 1, 23))
        model = Ridge(alpha=10).fit(a[near], y[near], sample_weight=(weight * np.where(gap == 0, 1, 0.3))[near])
        here = test.hour.to_numpy() == hour
        if here.any():
            result[here] = model.predict(b[here])
    return result


def network(train, y, test, operator):
    def inputs(d):
        x = linear_inputs(d, operator)
        for k in (1, 2, 3):
            x[f"hour_sin_{k}"], x[f"hour_cos_{k}"] = (f(2 * np.pi * k * d.hour / 24) for f in (np.sin, np.cos))
        x["early"] = (d.hour < 8).astype(float)
        return x

    a, b = (x.astype("float32") for x in scaled(inputs(train), inputs(test), 5))
    keep = np.random.default_rng(0).random(len(a)) < 0.5 ** (age(train) / 700)  # Older days are seen less often.
    spread = y.std()
    fits = [MLPRegressor((96, 48), alpha=1e-3, batch_size=256, max_iter=15, random_state=seed).fit(a[keep], y[keep] / spread)
            for seed in range(2)]
    return np.mean([fit.predict(b) for fit in fits], axis=0) * spread


def trees(train, y, test, operator):
    """Boosted trees. With the operator's forecast they predict only what is left after a bias fix."""
    names = input_names(train, operator)
    a, b, weight = train[names].apply(finite), test[names].apply(finite), 0.5 ** (age(train) / 500)
    options = dict(l2_regularization=1, max_features=0.5, max_iter=400, random_state=7, early_stopping=False)
    if not operator:
        model = HistGradientBoostingRegressor(learning_rate=0.05, min_samples_leaf=40, **options)
        return model.fit(a, y, sample_weight=weight).predict(b)
    a["start"], b["start"] = ((x.operator_ratio + x.operator_error_month.fillna(0)) for x in (a, b))
    left = y - a.start
    use = (left.abs() < 0.4).to_numpy()
    model = HistGradientBoostingRegressor(learning_rate=0.03, min_samples_leaf=80, max_leaf_nodes=15, **options)
    return b.start.to_numpy() + model.fit(a[use], left[use], sample_weight=weight[use]).predict(b)


KINDS = {"linear": linear, "network": network, "trees": trees}


def fit_month(rows: pd.DataFrame, month: pd.Timestamp) -> pd.DataFrame:
    """Predict one month for one grid. The last training day ends ten hours before the first issue time."""
    y = target(rows)
    known = (rows.day >= TRAIN_START) & (rows.day < month - pd.Timedelta(days=1)) & y.notna()
    train, test = rows[known], rows[(rows.day >= month) & (rows.day < month + pd.DateOffset(months=1))]
    result = pd.DataFrame(index=test.index)
    for kind, method in KINDS.items():
        result[f"own_{kind}"] = method(train, y[known], test, False)
        result[f"operator_{kind}"] = np.where(finite(test.operator_ratio).notna(), method(train, y[known], test, True), np.nan)
    return result


def predict_months(table: pd.DataFrame, first: str, last: str, jobs: int = 4) -> pd.DataFrame:
    """The six model outputs, as log ratios to the level, for whole months first..last."""
    months = pd.date_range(first, last, freq="MS")
    grids = [rows for _, rows in table.groupby("grid", sort=False)]
    return pd.concat(Parallel(n_jobs=jobs, verbose=5)(delayed(fit_month)(rows, month) for rows in grids for month in months))


def mix(rows: pd.DataFrame, outputs: pd.DataFrame, names: tuple[str, ...]) -> pd.Series:
    """Average the models, trusting those with the smaller recent errors on this grid.

    The newest error used for a day comes from two days before it: that whole day was over at issue time.
    """
    errors = outputs[list(names)].sub(target(rows), axis=0).abs()
    daily = errors.groupby(rows.day).mean().asfreq("D")
    recent = daily.ewm(halflife=MIX_HALFLIFE, ignore_na=True).mean().shift(2)
    excess = recent.sub(recent.min(axis=1), axis=0).div(recent.mean(axis=1), axis=0).fillna(0)
    weight = np.exp(-MIX_POWER * excess).reindex(rows.day).to_numpy()
    values = outputs[list(names)].to_numpy()
    weight = np.where(np.isfinite(values), weight, 0)
    return pd.Series(np.nansum(values * weight, axis=1) / weight.sum(axis=1), index=rows.index)


def range_width(rows: pd.DataFrame, prediction: pd.Series) -> pd.Series:
    """Half width of the 90% range, in log units, from this grid's last 60 finished days.

    Each day uses errors at the same hour and one hour either side. If ranges miss too often
    the next ones widen, and the other way round (adaptive conformal prediction).
    """
    size = (target(rows) - prediction).abs()
    errors = size.groupby([rows.day, rows.hour]).mean().unstack().asfreq("D").reindex(columns=range(24))
    past, days = errors.to_numpy(), errors.index
    width, rate = np.full(past.shape, np.nan), MISS_RATE
    for today in range(30, len(days)):
        newest = today - 2
        seen = np.isfinite(past[newest]) & np.isfinite(width[newest])
        if seen.any():
            missed = (past[newest][seen] > width[newest][seen]).mean()
            rate = float(np.clip(rate + RANGE_STEP * (MISS_RATE - missed), 0.005, 0.4))
        window = past[max(0, newest + 1 - RANGE_DAYS):newest + 1]
        for hour in range(24):
            sample = window[:, [(hour - 1) % 24, hour, (hour + 1) % 24]]
            sample = sample[np.isfinite(sample)]
            if len(sample) > 20:
                width[today, hour] = np.quantile(sample, min(1, (1 - rate) * (1 + 1 / len(sample))))
    lookup = pd.DataFrame(width, index=days).stack()
    return pd.Series(pd.MultiIndex.from_arrays([rows.day, rows.hour]).map(lookup), index=rows.index, dtype=float)


def forecasts(table: pd.DataFrame, outputs: pd.DataFrame) -> pd.DataFrame:
    """Megawatt forecasts for every hour the models predicted."""
    parts = []
    for _, rows in table.loc[outputs.index].groupby("grid", sort=False):
        out = outputs.loc[rows.index]
        part = rows[["grid", "time", "day", "hour", "actual", "operator", "last_week", "holiday"]].copy()
        own = mix(rows, out, OWN)
        combined = mix(rows, out, WITH_OPERATOR + OWN)
        for name, value in (("own", own), ("combined", combined)):
            width = range_width(rows, value)
            part[name] = rows.level * np.exp(value)
            part[f"{name}_low"], part[f"{name}_high"] = part[name] * np.exp(-width), part[name] * np.exp(width)
        # The strong simple rivals: the operator's number after fixing its average error at this hour
        # over the last 28 days, and one plain ridge regression that also sees the operator's number.
        part["operator_fixed"] = rows.operator * np.exp(rows.operator_error_month.fillna(0))
        part["one_ridge"] = rows.level * np.exp(out.operator_linear)
        parts.append(part)
    return pd.concat(parts)


VERSION_1_INPUTS = ["v1_hour", "v1_weekday", "v1_month", "v1_weekend", "v1_sin", "v1_cos", "v1_lag_48", "v1_lag_168",
                    "v1_temperature"]


def version_1(rows: pd.DataFrame, train_end: str, validation_end: str) -> pd.Series:
    """The first published model: nine inputs, one fit, squared error in megawatts.

    It used LightGBM. This is the same recipe in scikit-learn, with the number of trees picked on validation.
    """
    gap = pd.Timedelta(days=2)
    train_end, validation_end = (pd.Timestamp(day, tz="UTC") for day in (train_end, validation_end))
    complete = rows[VERSION_1_INPUTS + ["actual"]].notna().all(axis=1)
    train = rows[complete & (rows.time >= "2024-01-08") & (rows.time < train_end - gap)]
    validation = rows[complete & (rows.time >= train_end) & (rows.time < validation_end - gap)]
    model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.04, min_samples_leaf=30, random_state=7,
                                          early_stopping=False).fit(train[VERSION_1_INPUTS], train.actual)
    stages = [np.mean((validation.actual - p) ** 2) for p in model.staged_predict(validation[VERSION_1_INPUTS])]
    best = int(np.argmin(stages))
    test = rows[rows.time >= validation_end]
    for stage, prediction in enumerate(model.staged_predict(test[VERSION_1_INPUTS])):
        if stage == best:
            return pd.Series(prediction, index=test.index).where(complete)


def percent_errors(table: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    return table[names].div(table.actual, axis=0).sub(1).abs() * 100


def scored_hours(table: pd.DataFrame, names: list[str]) -> pd.Series:
    """Hours that count: real demand, every forecast present, and no obviously broken operator number."""
    fine = (table.actual > 0) & table[names].notna().all(axis=1)
    return fine & ((table.operator / table.actual - 1).abs() <= 0.5)


def paired_interval(errors: pd.DataFrame, new: str, old: str, grids: list[str], draws: int = 10_000) -> dict:
    """Difference in mean error, equal weight per grid. Whole calendar weeks are redrawn for all grids together."""
    difference = errors[new] - errors[old]
    week = errors.day.dt.to_period("W-SUN")
    inside = errors.grid.isin(grids)
    totals = difference[inside].groupby([week[inside], errors.grid[inside]]).agg(["sum", "count"]).unstack(fill_value=0)
    sums, counts = totals["sum"].to_numpy(), totals["count"].to_numpy()
    pick = np.random.default_rng(7).integers(0, len(sums), (draws, len(sums)))
    samples = (sums[pick].sum(axis=1) / counts[pick].sum(axis=1)).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"difference": float((sums.sum(axis=0) / counts.sum(axis=0)).mean()), "low": float(low), "high": float(high),
            "weeks": len(sums)}
