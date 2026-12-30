"""Download the public inputs. Finished files are kept, so a stopped run can resume.

    python scripts/download_data.py [last day, default 2026-12-28]
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from grids import GRIDS  # noqa: E402

RAW = ROOT / "data" / "raw"
EIA = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{}.csv"
WEATHER = "https://previous-runs-api.open-meteo.com/v1/forecast"
# "previous_day2" is the value forecast 48 hours before the hour it describes.
EARLY = {"hourly": "temperature_2m_previous_day2", "models": "gfs_seamless"}  # all that exists before 2024
FULL = {
    "hourly": "temperature_2m_previous_day2,dew_point_2m_previous_day2,"
              "wind_speed_10m_previous_day2,shortwave_radiation_previous_day2",
    "models": "gfs_seamless,ecmwf_ifs025,icon_seamless",
}


def download(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 1000:
        return
    with requests.get(url, timeout=120, stream=True) as response:
        response.raise_for_status()
        temporary = target.with_suffix(target.suffix + ".part")
        try:
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    handle.write(chunk)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def download_weather(target: Path, cities: list, first: str, last: str, query: dict) -> None:
    if target.exists():
        return
    params = {
        "latitude": ",".join(str(city[1]) for city in cities),
        "longitude": ",".join(str(city[2]) for city in cities),
        "start_date": first, "end_date": last, "timezone": "UTC", **query,
    }
    for wait in (65, 65, 600, 3600, 0):  # The free service limits calls per minute, hour and day.
        response = requests.get(WEATHER, params=params, timeout=300)
        if response.status_code != 429 or not wait:
            break
        print("rate limited, waiting", wait, response.text[:120], flush=True)
        time.sleep(wait)
    response.raise_for_status()
    body = response.json()
    body = body if isinstance(body, list) else [body]
    if len(body) != len(cities):
        raise ValueError(f"{target.name}: asked for {len(cities)} places, got {len(body)}")
    temporary = target.with_suffix(".part")
    temporary.write_bytes(gzip.compress(json.dumps([place["hourly"] for place in body]).encode()))
    temporary.replace(target)


def halves(first_year: int, last: date):
    for year in range(first_year, last.year + 1):
        yield f"{year}_Jan_Jun", f"{year}-01-01", min(date(year, 6, 30), last).isoformat()
        if last > date(year, 6, 30):
            yield f"{year}_Jul_Dec", f"{year}-07-01", min(date(year, 12, 31), last).isoformat()


def main() -> None:
    last = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2026, 12, 28)
    RAW.mkdir(parents=True, exist_ok=True)
    for name, _, _ in halves(2021, last):
        download(EIA.format(name), RAW / f"EIA930_BALANCE_{name}.csv")
    # Newest first: if the daily limit stops the run, the most useful years are already saved.
    for name, first, end in reversed(list(halves(2021, last))):
        for grid, (_, _, cities) in GRIDS.items():
            query = FULL if first >= "2024" else EARLY
            download_weather(RAW / f"weather_{grid}_{name}.json.gz", cities, max(first, "2021-04-01"), end, query)
            # One city and the 24-hour-old forecast: the inputs of the first version of this project.
            if first >= "2024":
                download_weather(RAW / f"weather_v1_{grid}_{name}.json.gz", cities[:1], first, end,
                                 {"hourly": "temperature_2m_previous_day1"})
        print(name, "ready", flush=True)


if __name__ == "__main__":
    main()
