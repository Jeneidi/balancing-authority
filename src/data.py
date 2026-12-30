"""Load the raw files and build one table per grid with inputs that stop at 10:00 the day before.

Rules for "known at issue time" (10:00 local time on the day before the target day):
- Demand: hours that ended at 08:00 or earlier. EIA shows an hour about one hour after it ends.
- Weather: only the forecast made 48 hours before each hour, so it is at least nine hours old
  at issue time for the last hour of the target day. Weather models publish within nine hours.
- The operator's own forecast for the target day: used by the combined forecast only. EIA does not say
  when the operator made it, so it is the one input we cannot place before 10:00.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from grids import GRIDS

ISSUE_HOUR = 10
REPORTING_DELAY = pd.Timedelta(hours=2)
HOUR = pd.Timedelta(hours=1)
MODELS = ("gfs_seamless", "ecmwf_ifs025", "icon_seamless")
COLUMNS = {
    "Balancing Authority": "grid",
    "UTC Time at End of Hour": "time",
    "Demand Forecast (MW)": "operator",
    "Demand (MW)": "reported",
    "Demand (MW) (Adjusted)": "adjusted",
}


def load_eia(raw: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(raw.glob("EIA930_BALANCE_*.csv")):
        frame = pd.read_csv(path, usecols=list(COLUMNS), low_memory=False, thousands=",").rename(columns=COLUMNS)
        frames.append(frame[frame.grid.isin(GRIDS)])
    if not frames:
        raise FileNotFoundError(f"No EIA files in {raw}")
    result = pd.concat(frames, ignore_index=True)
    result["time"] = pd.to_datetime(result.time, format="%m/%d/%Y %I:%M:%S %p", utc=True)
    for column in ("operator", "reported", "adjusted"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.drop_duplicates(["grid", "time"]).sort_values(["grid", "time"])
    # Score against EIA's adjusted demand, as version 1 did. Never feed it to a model as an input:
    # the adjustment may have been made later.
    result["actual"] = result.adjusted.fillna(result.reported)
    return result.drop(columns="adjusted").reset_index(drop=True)


def clean_history(reported: pd.Series) -> pd.Series:
    """Drop impossible meter values using earlier values only."""
    usual = reported.where(reported > 0).rolling(28 * 24, min_periods=24).median().shift(1)
    return reported.where((reported > 0) & ~(reported > 2.5 * usual) & ~(reported < 0.3 * usual))


def load_weather(raw: Path, grid: str) -> pd.DataFrame:
    """City forecasts averaged over the grid, by people. One column per variable."""
    weights = np.array([city[3] for city in GRIDS[grid][2]])
    parts = []
    for path in sorted(raw.glob(f"weather_{grid}_*.json.gz")):
        places = json.loads(gzip.decompress(path.read_bytes()))
        index = pd.to_datetime(places[0]["time"], utc=True)
        part = {}
        for variable in ("temperature_2m", "dew_point_2m", "wind_speed_10m", "shortwave_radiation"):
            models = []
            for model in MODELS:
                values = [place.get(f"{variable}_previous_day2_{model}",
                                    place.get(f"{variable}_previous_day2") if model == MODELS[0] else None)
                          for place in places]
                if values[0] is not None:
                    models.append(np.array(values, dtype=float))
            if not models:
                continue
            stack = np.stack(models)  # models x cities x hours
            count = np.isfinite(stack).sum(axis=0)
            city = np.divide(np.nansum(stack, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0)
            part[variable] = weighted(city, weights)
            if variable == "temperature_2m":
                part["cooling"] = weighted(np.maximum(city - 18, 0), weights)
                part["heating"] = weighted(np.maximum(15 - city, 0), weights)
                part["temperature_gfs"] = weighted(stack[0], weights)
        parts.append(pd.DataFrame(part, index=index))
    if not parts:
        raise FileNotFoundError(f"No weather for {grid} in {raw}")
    return pd.concat(parts).groupby(level=0).first().sort_index()


def weighted(city: np.ndarray, weights: np.ndarray) -> np.ndarray:
    known = np.isfinite(city)
    total = (known * weights[:, None]).sum(axis=0)
    return np.divide(np.nansum(city * weights[:, None], axis=0), total,
                     out=np.full(total.shape, np.nan), where=total > 0)


def holidays(first: int, last: int) -> dict[pd.Timestamp, str]:
    """US holidays that move demand, on the weekday most offices close."""
    days = {}
    for year in range(first, last + 1):
        def nth(month: int, weekday: int, count: int) -> pd.Timestamp:
            start = pd.Timestamp(year, month, 1)
            return start + pd.Timedelta(days=(weekday - start.dayofweek) % 7 + 7 * (count - 1))

        easter = _easter(year)
        for month, day, name in ((1, 1, "New Year's Day"), (6, 19, "Juneteenth"), (7, 4, "Independence Day"),
                                 (11, 11, "Veterans Day"), (12, 24, "Christmas Eve"), (12, 25, "Christmas Day"),
                                 (12, 31, "New Year's Eve")):
            date = pd.Timestamp(year, month, day)
            days[date] = name
            if name in ("New Year's Day", "Juneteenth", "Independence Day", "Christmas Day"):
                if date.dayofweek == 6:
                    days.setdefault(date + pd.Timedelta(days=1), name + " (observed)")
                elif date.dayofweek == 5:
                    days.setdefault(date - pd.Timedelta(days=1), name + " (observed)")
        memorial = nth(6, 0, 1) - pd.Timedelta(days=7)
        thanksgiving = nth(11, 3, 4)
        days.update({
            nth(1, 0, 3): "Martin Luther King Day", nth(2, 0, 3): "Presidents Day", easter - pd.Timedelta(days=2): "Good Friday",
            easter: "Easter", memorial: "Memorial Day", nth(9, 0, 1): "Labor Day", nth(10, 0, 2): "Columbus Day",
            thanksgiving: "Thanksgiving", thanksgiving + pd.Timedelta(days=1): "Day after Thanksgiving",
        })
    return days


def _easter(year: int) -> pd.Timestamp:
    from dateutil.easter import easter

    return pd.Timestamp(easter(year))


# How much each holiday looks like a Sunday, from public knowledge, not fitted. 2 = nearly everything shuts.
HOLIDAY_SIZE = {"Christmas Day": 2, "Thanksgiving": 2, "New Year's Day": 2, "Independence Day": 2, "Memorial Day": 2,
                "Labor Day": 2, "Day after Thanksgiving": 1.5, "Christmas Eve": 1.5, "New Year's Eve": 1,
                "Martin Luther King Day": 0.7, "Presidents Day": 0.5, "Good Friday": 0.7, "Easter": 1, "Juneteenth": 0.5,
                "Veterans Day": 0.3, "Columbus Day": 0.3}


def add_version_1(table: pd.DataFrame, raw: Path) -> pd.DataFrame:
    """The nine inputs of the first published model, with its own rules: 48-hour lag, one city, 24-hour-old weather."""
    grid = table.grid.iloc[0]
    actual = table.set_index("time").actual
    # Version 1 read the local time at the END of the hour.
    local = table.time.dt.tz_convert(GRIDS[grid][1])
    table["v1_hour"], table["v1_weekday"], table["v1_month"] = local.dt.hour, local.dt.dayofweek, local.dt.month
    table["v1_weekend"] = (table.v1_weekday >= 5).astype(int)
    table["v1_sin"], table["v1_cos"] = (f(2 * np.pi * table.v1_weekday / 7) for f in (np.sin, np.cos))
    for hours in (48, 168):
        table[f"v1_lag_{hours}"] = actual.reindex(table.time - hours * HOUR).to_numpy()
    parts = []
    for path in sorted(raw.glob(f"weather_v1_{grid}_*.json.gz")):
        hourly = json.loads(gzip.decompress(path.read_bytes()))[0]
        parts.append(pd.Series(hourly["temperature_2m_previous_day1"], pd.to_datetime(hourly["time"], utc=True), dtype=float))
    table["v1_temperature"] = pd.concat(parts).reindex(table.time).to_numpy()
    return table


def load_table(raw: Path) -> pd.DataFrame:
    eia = load_eia(raw)
    return pd.concat([add_version_1(build_table(grid, eia, load_weather(raw, grid)), raw) for grid in GRIDS], ignore_index=True)


def build_table(grid: str, eia: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    zone = GRIDS[grid][1]
    rows = eia[eia.grid == grid].set_index("time")
    index = pd.date_range(rows.index.min(), rows.index.max(), freq="h")
    rows = rows.reindex(index)
    history = clean_history(rows.reported)
    operator = rows.operator.where(rows.operator > 0)
    # "actual" is only for scoring. "label" is what models learn from: demand as first reported, cleaned causally.
    table = pd.DataFrame({"time": index, "actual": rows.actual.to_numpy(), "label": history.to_numpy(),
                          "operator": operator.to_numpy()})
    # The stamp is the end of the hour, so hour 24 belongs to the day that is ending.
    start = (table.time - HOUR).dt.tz_convert(zone).dt.tz_localize(None)
    table["day"] = start.dt.normalize()
    table["hour"] = start.dt.hour
    # 10:00 local time on the day before; the zone's clock changes happen at 02:00, never near 10:00.
    issue = (table.day - pd.Timedelta(days=1) + pd.Timedelta(hours=ISSUE_HOUR)).dt.tz_localize(zone).dt.tz_convert("UTC")
    table["issue"] = issue
    table["last_known"] = issue - REPORTING_DELAY
    lead = (table.time - table.last_known) // HOUR
    table["lead"] = lead

    def back(series: pd.Series, hours) -> np.ndarray:
        """Value a number of hours earlier; missing when it was not yet known."""
        when = table.time - pd.to_timedelta(hours, unit="h")
        return np.where(when <= table.last_known, series.reindex(when).to_numpy(), np.nan)

    def as_of(series: pd.Series) -> np.ndarray:
        return series.reindex(table.last_known).to_numpy()

    level = history.rolling(168, min_periods=100).mean()
    table["level"] = as_of(level)
    base = table.level.to_numpy()
    for hours in (24, 48, 72, 168, 336):
        table[f"lag_{hours}"] = back(history, hours) / base
    same_hour = pd.concat([history.shift(24 * k) for k in range(7)], axis=1)
    week_mean = same_hour.mean(axis=1)
    # Two days back is the newest day whose same hour is always known.
    table["same_hour_week"] = back(week_mean, 48) / base
    for hours in (3, 24, 72):
        table[f"mean_{hours}"] = as_of(history.rolling(hours, min_periods=max(2, hours // 2)).mean()) / base
    table["mean_672"] = as_of(history.rolling(672, min_periods=300).mean()) / base
    # This morning against the same hours one day and one week before.
    morning = history.rolling(6, min_periods=4).mean()
    table["morning_vs_day"] = as_of(morning) / as_of(morning.shift(24)) - 1
    table["morning_vs_week"] = as_of(morning) / as_of(morning.shift(168)) - 1

    # Weather stamps are instants; an hour's mean is close to the average of its two ends.
    weather = weather.reindex(pd.date_range(weather.index.min(), weather.index.max(), freq="h"))
    hourly = (weather + weather.shift(1)) / 2
    for name in weather:
        table[name] = hourly[name].reindex(table.time).to_numpy()
    temperature = hourly.temperature_2m
    for hours in (24, 48, 168):
        table[f"temperature_mean_{hours}"] = temperature.rolling(hours, min_periods=hours // 2).mean().reindex(table.time).to_numpy()
    for hours in (3, 24, 48, 168):
        table[f"temperature_lag_{hours}"] = temperature.shift(hours).reindex(table.time).to_numpy()
    daily = table.groupby("day").temperature_2m
    table["temperature_day_max"] = daily.transform("max")
    table["temperature_day_min"] = daily.transform("min")
    for name in ("cooling", "heating"):
        table[f"{name}_mean_24"] = hourly[name].rolling(24, min_periods=12).mean().reindex(table.time).to_numpy()
        # Weather behind the level: the same 168 hours the demand level was measured on.
        table[f"{name}_level"] = as_of(hourly[name].rolling(168, min_periods=84).mean())
        table[f"{name}_morning"] = as_of(hourly[name].rolling(6, min_periods=3).mean())

    named = holidays(index[0].year - 1, index[-1].year + 1)
    size = {day: HOLIDAY_SIZE.get(name.removesuffix(" (observed)"), 0) for day, name in named.items()}
    table["holiday"] = table.day.map(named).fillna("")
    table["holiday_size"] = table.day.map(size).fillna(0.0)
    for shift in (-1, 1, 2, 7):
        table[f"holiday_size_{shift}"] = (table.day - pd.Timedelta(days=shift)).map(size).fillna(0.0)
    table["weekday"] = table.day.dt.dayofweek
    year_angle = 2 * np.pi * table.day.dt.dayofyear / 365.25
    table["year_sin"], table["year_cos"] = np.sin(year_angle), np.cos(year_angle)
    table["trend"] = (table.day - pd.Timestamp("2021-01-01")).dt.days / 365.25

    # Operator inputs: today's published forecast and how wrong it was at this hour lately.
    ratio = np.log(history / operator)
    ratio = ratio.where(ratio.abs() < 0.5)
    table["operator_ratio"] = np.log(table.operator / base)
    for hours in (24, 48, 72, 168):
        table[f"operator_error_{hours}"] = back(ratio, hours)
    recent = pd.concat([ratio.shift(24 * k) for k in range(28)], axis=1)
    table["operator_error_week"] = back(recent.iloc[:, :7].mean(axis=1), 48)
    table["operator_error_month"] = back(recent.mean(axis=1), 48)
    table["operator_error_last_day"] = as_of(ratio.rolling(24, min_periods=12).mean())
    table["operator_error_morning"] = as_of(ratio.rolling(6, min_periods=3).mean())
    table["last_week"] = back(history, 168)
    table.insert(0, "grid", grid)
    return table
