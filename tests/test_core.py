import gzip
import json
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import model  # noqa: E402
from data import build_table, clean_history, holidays, load_eia, load_weather  # noqa: E402
from grids import GRIDS, HEADLINE, NOT_A_FORECAST  # noqa: E402

GRID = "TVA"


def fake_inputs(days=150, seed=0):
    time = pd.date_range("2025-01-01 06:00", periods=days * 24, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    hour = np.arange(len(time))
    warm = 15 + 10 * np.sin(hour / 24 / 58) + 5 * np.sin(hour * 2 * np.pi / 24)
    demand = 20000 + 300 * np.abs(warm - 17) + 2000 * np.sin(hour * 2 * np.pi / 24) + rng.normal(0, 200, len(time))
    eia = pd.DataFrame({"grid": GRID, "time": time, "operator": demand * 1.03 + rng.normal(0, 300, len(time)),
                        "reported": demand, "actual": demand})
    weather = pd.DataFrame({
        "temperature_2m": warm, "temperature_gfs": warm, "cooling": np.maximum(warm - 18, 0), "heating": np.maximum(15 - warm, 0),
        "dew_point_2m": warm - 5, "wind_speed_10m": 10.0, "shortwave_radiation": 100.0}, index=time)
    return eia, weather


def test_inputs_do_not_change_when_the_future_changes():
    """Every input for a day is the same whatever happens after 08:00 the day before."""
    eia, weather = fake_inputs(60)
    before = build_table(GRID, eia, weather)
    day = pd.Timestamp("2025-02-20")
    rows = before[before.day == day]
    assert len(rows) == 24
    assert rows.issue.iloc[0] == pd.Timestamp("2025-02-19 10:00", tz="America/Chicago")
    assert rows.last_known.iloc[0] == pd.Timestamp("2025-02-19 08:00", tz="America/Chicago")
    changed = eia.copy()
    late = changed.time > rows.last_known.iloc[0]
    changed.loc[late, ["reported", "actual"]] *= 1.5
    # The operator's number for the target day itself is an input; those for later days are not.
    changed.loc[changed.time > rows.time.max(), "operator"] *= 1.5
    after = build_table(GRID, changed, weather)
    inputs = [name for name in before if name not in ("actual", "label")]
    pd.testing.assert_frame_equal(before.loc[rows.index, inputs], after.loc[rows.index, inputs])
    # The check has teeth: changing one hour that was known does move the inputs.
    changed = eia.copy()
    changed.loc[changed.time == rows.last_known.iloc[0], "reported"] *= 1.1
    assert not before.loc[rows.index, "mean_3"].equals(build_table(GRID, changed, weather).loc[rows.index, "mean_3"])


def test_training_mixing_and_ranges_ignore_later_demand():
    eia, weather = fake_inputs()
    table = build_table(GRID, eia, weather)
    month = pd.Timestamp("2025-05-01")
    broken = table.copy()
    late = broken.day >= month - pd.Timedelta(days=1)
    broken.loc[late, ["label", "actual"]] *= 2
    quick = {"linear": model.linear}
    with patch.object(model, "TRAIN_START", pd.Timestamp("2025-02-01")), patch.object(model, "KINDS", quick):
        first, second = model.fit_month(table, month), model.fit_month(broken, month)
    pd.testing.assert_frame_equal(first, second)

    rows = table[table.day >= "2025-02-15"]
    noise = np.random.default_rng(1).normal(0, 0.03, (len(rows), 2))
    out = pd.DataFrame(noise + model.target(rows).to_numpy()[:, None], index=rows.index, columns=["a", "b"])
    today = pd.Timestamp("2025-05-10")
    broken = rows.copy()
    broken.loc[broken.day >= today - pd.Timedelta(days=1), "label"] *= 1.3
    here = rows.day == today
    one, two = model.mix(rows, out, ("a", "b")), model.mix(broken, out, ("a", "b"))
    assert one[here].notna().all() and one[here].equals(two[here])
    assert not one[rows.day > today + pd.Timedelta(days=2)].equals(two[rows.day > today + pd.Timedelta(days=2)])
    wide, same = model.range_width(rows, one), model.range_width(broken, one)
    assert wide[here].notna().all() and wide[here].equals(same[here])


def test_ranges_hold_nine_times_in_ten_on_plain_noise():
    eia, weather = fake_inputs(400)
    rows = build_table(GRID, eia, weather)
    rows = rows[rows.level.notna()]
    guess = model.target(rows) + np.random.default_rng(2).normal(0, 0.02, len(rows))
    width = model.range_width(rows, guess)
    known = width.notna()
    assert ((model.target(rows) - guess).abs() <= width)[known].mean() == pytest.approx(0.9, abs=0.015)


def test_missing_operator_number_falls_back_to_own_models():
    eia, weather = fake_inputs(60)
    rows = build_table(GRID, eia, weather)
    rows = rows[rows.level.notna()]
    out = pd.DataFrame({name: 0.1 for name in model.OWN + model.WITH_OPERATOR}, index=rows.index)
    out[list(model.WITH_OPERATOR)] = np.nan
    assert np.allclose(model.mix(rows, out, model.WITH_OPERATOR + model.OWN), 0.1)


def test_clean_history_uses_earlier_values_only():
    values = pd.Series(np.full(200, 100.0))
    values[[50, 120, 130]] = [9_971_121, 0, 10]
    cleaned = clean_history(values)
    assert cleaned.isna().sum() == 3 and cleaned.isna()[[50, 120, 130]].all()


def test_holidays():
    named = holidays(2026, 2026)
    for day, name in {"2026-11-26": "Thanksgiving", "2026-05-25": "Memorial Day", "2026-09-07": "Labor Day",
                      "2026-07-03": "Independence Day (observed)", "2026-04-03": "Good Friday"}.items():
        assert named[pd.Timestamp(day)] == name


def test_paired_interval_redraws_weeks():
    day = pd.date_range("2026-01-05", periods=70).repeat(2)
    errors = pd.DataFrame({"day": day, "grid": ["A", "B"] * 70, "new": 1.0, "old": 2.0})
    result = model.paired_interval(errors, "new", "old", ["A", "B"], draws=200)
    assert result == {"difference": -1.0, "low": -1.0, "high": -1.0, "weeks": 10}


def test_eia_loader_and_weather_average(tmp_path):
    row = {"Balancing Authority": GRID, "UTC Time at End of Hour": "12/18/2024 3:00:00 PM", "Demand Forecast (MW)": None,
           "Demand (MW)": 9971121, "Demand (MW) (Adjusted)": 16915}
    pd.DataFrame([row]).to_csv(tmp_path / "EIA930_BALANCE_test.csv", index=False)
    loaded = load_eia(tmp_path).iloc[0]
    assert loaded.actual == 16915 and loaded.reported == 9971121 and pd.isna(loaded.operator)

    cities = GRIDS[GRID][2]
    place = {"time": ["2024-01-01T00:00"], "temperature_2m_previous_day2_gfs_seamless": [10.0],
             "temperature_2m_previous_day2_ecmwf_ifs025": [None], "temperature_2m_previous_day2_icon_seamless": [20.0]}
    path = tmp_path / f"weather_{GRID}_test.json.gz"
    path.write_bytes(gzip.compress(json.dumps([place] * len(cities)).encode()))
    assert load_weather(tmp_path, GRID).temperature_2m.iloc[0] == pytest.approx(15)


def test_interrupted_download_is_not_kept(tmp_path):
    from scripts.download_data import download

    def interrupted(chunk_size):
        yield b"x" * 1001
        raise ConnectionError

    with patch("requests.get") as get:
        get.return_value.__enter__.return_value = Mock(iter_content=interrupted)
        with pytest.raises(ConnectionError):
            download("https://www.eia.gov/x.csv", tmp_path / "input.csv")
    assert not list(tmp_path.iterdir())


@pytest.fixture(scope="module")
def published():
    return json.loads((ROOT / "site/data/results.json").read_text())


def test_published_scores_follow_from_published_hours(published):
    names = ["combined", "own", "one_ridge", "operator_fixed", "operator", "version_1", "last_week"]
    assert published["headline_grids"] == list(HEADLINE) and set(published["left_out_of_headline"]) == set(NOT_A_FORECAST)
    parts = []
    for grid, saved in published["series"].items():
        rows = pd.DataFrame({key: saved[key] for key in saved if key not in ("start", "hours_in_day")}, dtype=float)
        hours = pd.Series(saved["hours_in_day"])
        rows["day"], rows["grid"] = pd.to_datetime(hours.index.repeat(hours)), grid
        rows["time"] = pd.date_range(saved["start"], periods=len(rows), freq="h")
        assert rows.day.min() == pd.Timestamp("2026-07-01") and rows.day.nunique() == 180
        parts.append(rows)
    rows = pd.concat(parts, ignore_index=True)
    ok = model.scored_hours(rows, names)
    errors = model.percent_errors(rows[ok], names).assign(grid=rows.grid, day=rows.day)
    means = errors.groupby("grid")[names].mean()
    test = published["test"]
    for grid in GRIDS:
        assert int(ok[rows.grid == grid].sum()) == test["grids"][grid]["hours"]
        for name in names:
            assert means.loc[grid, name] == pytest.approx(test["grids"][grid][name], abs=0.01)
        held = rows.actual.between(rows.combined_low, rows.combined_high)[ok & (rows.grid == grid)].mean() * 100
        assert held == pytest.approx(test["grids"][grid]["coverage"], abs=0.1)
    for name in names:
        assert means.loc[list(HEADLINE), name].mean() == pytest.approx(test["headline"][name], abs=0.01)
    for pair, saved in test["pairs"].items():
        again = model.paired_interval(errors, *pair.split(" minus "), list(HEADLINE))
        assert [again[k] for k in ("difference", "low", "high")] == pytest.approx([saved[k] for k in ("difference", "low", "high")], abs=0.01)


def test_readme_and_page_show_the_published_numbers(published):
    readme, page = (ROOT / "README.md").read_text(), (ROOT / "site/index.html").read_text()
    head = published["test"]["headline"]
    for name in ("combined", "operator", "operator_fixed", "own", "one_ridge", "version_1"):
        assert f"{head[name]:.2f}%" in readme and f"{head[name]:.2f}%" in page, name
    for name in ("combined minus operator", "combined minus operator_fixed", "own minus operator"):
        pair = published["test"]["pairs"][name]
        assert f"{pair['difference']:+.2f} ({pair['low']:+.2f} to {pair['high']:+.2f})" in readme, name
    for grid, row in published["test"]["grids"].items():
        cells = " | ".join(f"{row[k]:.2f}%" for k in ("combined", "own", "operator_fixed", "operator"))
        assert f"| {cells} | {row['coverage']:.1f}% |" in readme, grid
        if grid in HEADLINE:
            assert (f"<td><b>{row['combined']:.2f}%</b></td><td>{row['own']:.2f}%</td>"
                    f"<td>{row['operator_fixed']:.2f}%</td><td>{row['operator']:.2f}%</td>") in page, grid
    own_wins = [grid for grid in HEADLINE if published["test"]["grids"][grid]["own"] < published["test"]["grids"][grid]["operator"]]
    assert own_wins == ["PJM", "MISO"] and "2 of 8 grids (PJM and MISO)" in readme
