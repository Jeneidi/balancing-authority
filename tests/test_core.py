import json
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecast import FEATURES, add_features, bootstrap_ci, load_eia, mape, train_and_evaluate


def test_mape_and_bootstrap_are_deterministic():
    assert round(mape([100, 200], [110, 180]), 6) == 10.0
    assert bootstrap_ci([1, 2, 3], seed=7, draws=20) == bootstrap_ci([1, 2, 3], seed=7, draws=20)


def test_exact_lags_across_gaps():
    timestamps = pd.date_range("2025-01-01", periods=200, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "timestamp": timestamps,
        "local_timestamp": timestamps.tz_convert("America/New_York").tz_localize(None),
        "demand": np.arange(200, dtype=float) + 1000,
        "operator_forecast": np.arange(200, dtype=float) + 1000,
    })
    weather = pd.DataFrame({
        "timestamp": timestamps,
        "temperature_forecast_c": np.linspace(10, 20, len(timestamps)),
    })
    result = add_features(frame.drop(index=180), weather)
    assert result[FEATURES].notna().all().all()
    last = result.iloc[-1]
    assert last["demand_lag_168"] == 1031
    assert last["demand_lag_48"] == 1151
    assert "demand_lag_24" not in FEATURES
    assert "operator_forecast" not in FEATURES
    assert timestamps[199] not in set(add_features(frame.drop(index=31), weather).timestamp)


@pytest.mark.parametrize("actual,predicted", [([], []), ([0], [1]), ([2], [np.nan]), ([1, 2], [1])])
def test_invalid_scores_raise(actual, predicted):
    with pytest.raises(ValueError):
        mape(actual, predicted)


def test_eia_loader_prefers_adjusted_demand(tmp_path):
    row = {
        "Balancing Authority": "TVA",
        "Data Date": "12/18/2024",
        "Hour Number": 9,
        "Local Time at End of Hour": "12/18/2024 9:00:00 AM",
        "UTC Time at End of Hour": "12/18/2024 3:00:00 PM",
        "Demand Forecast (MW)": None,
        "Demand (MW)": 9971121,
        "Demand (MW) (Adjusted)": 16915,
    }
    pd.DataFrame([row]).to_csv(tmp_path / "EIA930_BALANCE_test.csv", index=False)

    result = load_eia(tmp_path)

    assert result.loc[0, "demand"] == 16915
    assert pd.isna(result.loc[0, "operator_forecast"])


@pytest.fixture
def experiment():
    timestamps = pd.to_datetime([
        "2025-06-20", "2025-06-30", "2025-07-01", "2025-12-20", "2025-12-31",
        "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05", "2026-07-01",
    ], utc=True)
    frame = pd.DataFrame(1, index=timestamps, columns=FEATURES)
    frame["timestamp"] = timestamps
    frame["demand"] = [100, 100, 90, 110, 999, 100, 200, 150, 100, 50, 100]
    frame["operator_forecast"] = [100] * 5 + [110, 100, 0, np.nan, -1, 100]
    frame["demand_lag_168"] = 120
    model = Mock(best_iteration_=1)
    model.predict.side_effect = lambda x, **kwargs: np.full(len(x), 100.)
    with patch("forecast.LGBMRegressor", return_value=model):
        yield train_and_evaluate(frame, "DUK"), model


def test_paired_hours(experiment):
    result, _ = experiment
    assert result["rows"] == result["days"] == 2
    assert result["model_mape"] == 25
    assert result["operator_mape"] == 30
    assert result["last_week_mape"] == pytest.approx(30)
    assert result["win_rate"] == 50  # A tie is not a win.
    assert len(result["excluded_operator_hours"]) == 3


def test_split_and_interval(experiment):
    result, model = experiment
    assert model.fit.call_args.args[1].tolist() == [100]
    assert model.fit.call_args.kwargs["eval_set"][0][1].tolist() == [90, 110]
    assert result["interval_lower_error"] == -9
    assert result["interval_upper_error"] == 9
    assert result["coverage_90"] == 50


def test_published_scores():
    root = Path(__file__).resolve().parents[1]
    results = json.loads((root / "site/data/results.json").read_text())["authorities"]
    assert [r["authority"] for r in results] == ["FPL", "DUK", "TVA"]
    for result in results:
        rows = pd.DataFrame(result["series"])
        assert rows.operator_forecast.gt(0).all()
        assert len(rows) == result["rows"]
        assert rows.timestamp.is_unique
        excluded = result["excluded_operator_hours"]
        assert all(r["operator_forecast"] is None or r["operator_forecast"] <= 0 for r in excluded)
        times = rows.timestamp.tolist() + [r["timestamp"] for r in excluded]
        assert pd.to_datetime(times, format="ISO8601").sort_values().equals(
            pd.date_range("2026-01-01", periods=181 * 24, freq="h", tz="UTC")
        )
        errors = rows[["prediction", "operator_forecast", "last_week"]].div(rows.demand, axis=0).sub(1).abs() * 100
        for column, key in zip(errors, ["model_mape", "operator_mape", "last_week_mape"]):
            assert errors[column].mean() == pytest.approx(result[key])
        daily = errors.groupby(rows.day).mean()
        assert len(daily) == result["days"]
        saved = pd.DataFrame(result["daily"]).set_index("day")
        assert saved.index.equals(daily.index)
        np.testing.assert_allclose(saved[["model_mape", "operator_mape", "last_week_mape"]], daily)
        assert saved.model_wins.equals(daily.prediction < daily.operator_forecast)
        assert (daily.prediction < daily.operator_forecast).mean() * 100 == pytest.approx(result["win_rate"])
        assert rows.demand.between(rows.lower, rows.upper).mean() * 100 == pytest.approx(result["coverage_90"])
        assert bootstrap_ci(daily.prediction) == pytest.approx((result["model_ci_low"], result["model_ci_high"]))


def test_incomplete_history_stops_publication(tmp_path):
    from forecast import build_results

    output = tmp_path / "results.json"
    output.write_text("previous run")
    partial = pd.DataFrame({"Balancing Authority": ["DUK"], "timestamp": [pd.Timestamp("2026-01-01", tz="UTC")]})
    with patch("forecast.load_eia", return_value=partial), pytest.raises(ValueError, match="incomplete EIA"):
        build_results(tmp_path, output)
    assert output.read_text() == "previous run"


def test_interrupted_download_is_not_cached(tmp_path):
    from scripts.download_data import download

    def interrupted(chunk_size):
        yield b"x" * 1001
        raise ConnectionError

    target = tmp_path / "input.csv"
    with patch("requests.get") as get:
        get.return_value.__enter__.return_value.iter_content = interrupted
        with pytest.raises(ConnectionError):
            download("https://example.org", target)
    assert not list(tmp_path.iterdir())


def test_published_tables_match_results():
    root = Path(__file__).resolve().parents[1]
    results = json.loads((root / "site/data/results.json").read_text())["authorities"]
    readme = (root / "README.md").read_text()
    html = (root / "site/index.html").read_text()
    keys = ["model_mape", "operator_mape", "last_week_mape", "win_rate", "coverage_90"]
    for key in keys[:3]:
        average = np.mean([r[key] for r in results])
        assert f"{average:.2f}%" in " ".join(readme.splitlines()[:5])
        assert f"{average:.2f}%" in html
    for r in results:
        scores = " | ".join(f"{r[key]:.2f}%" for key in keys)
        assert f"| {r['authority']} | {r['rows']:,} | {scores} |" in readme
        assert f"{r['model_mape']:.2f}%</b></td><td><b>{r['operator_mape']:.2f}%" in html
        assert f"{r['best_iteration']} for {r['authority']}" in html
    for key in keys + ["model_ci_low", "model_ci_high"]:
        assert "".join(f"<td>{r[key]:.2f}</td>" for r in results) in html
