"""Open-Meteo numerical weather prediction for the station's coordinates.

The Previous Runs API archives what the model predicted at fixed lead times. `_previous_dayN` (issued N×24h
before each valid hour) is used for training and backtests so features never contain information unavailable
at the origin: day 1 for the 24h models, days 1-7 lead-matched for the 7-day model. `_previous_day0` (the live
run) is used for the real forecast.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
DATA_DIR = Path("data")
LEAD_DAYS = tuple(range(1, 8))

# Open-Meteo hourly name -> our column name. Precipitation is the sum over the preceding hour, so it is
# shifted in `_frame` to match Tempest left-labelled hourly buckets.
NWP_VARIABLES = {
    "precipitation": "nwp_precip_mm",
    "precipitation_probability": "nwp_precip_prob",
    "temperature_2m": "nwp_temperature_c",
    "relative_humidity_2m": "nwp_humidity_pct",
    "pressure_msl": "nwp_pressure_msl",
    "wind_speed_10m": "nwp_wind_ms",
    "wind_gusts_10m": "nwp_gust_ms",
    "cloud_cover": "nwp_cloud_pct",
    "cape": "nwp_cape",
}
NWP_COLUMNS = list(NWP_VARIABLES.values())


def history_path(lead_day: int) -> Path:
    return DATA_DIR / f"nwp_day{lead_day}.parquet"


def fetch_history(
    latitude: float, longitude: float, start: pd.Timestamp, end: pd.Timestamp, lead_day: int
) -> pd.DataFrame:
    """Forecasts issued `lead_day` days before every hour in [start, end]; one request covers years."""
    df = _get(
        latitude,
        longitude,
        lead_day=lead_day,
        start_date=start.strftime("%Y-%m-%d"),
        end_date=end.strftime("%Y-%m-%d"),
    )
    DATA_DIR.mkdir(exist_ok=True)
    df.to_parquet(history_path(lead_day))
    return df


def fetch_current(latitude: float, longitude: float, forecast_days: int = 2) -> pd.DataFrame:
    """The live model run: the last two days plus the next `forecast_days`."""
    return _get(latitude, longitude, lead_day=0, past_days=2, forecast_days=forecast_days)


def load_history(lead_day: int = 1) -> pd.DataFrame:
    path = history_path(lead_day)
    if not path.exists():
        raise SystemExit(f"no NWP archive for lead day {lead_day}; run `tempest fetch` first")
    return pd.read_parquet(path)


def _get(latitude: float, longitude: float, lead_day: int, **time_params) -> pd.DataFrame:
    suffix = f"_previous_day{lead_day}"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(f"{v}{suffix}" for v in NWP_VARIABLES),
        "timezone": "UTC",
        "wind_speed_unit": "ms",
        **time_params,
    }
    resp = httpx.get(URL, params=params, timeout=120.0)
    resp.raise_for_status()
    payload = resp.json()
    if "hourly" not in payload:
        raise RuntimeError(f"Open-Meteo error: {payload.get('reason', payload)}")
    return _frame(payload["hourly"], suffix)


def _frame(hourly: dict, suffix: str) -> pd.DataFrame:
    index = pd.to_datetime(hourly["time"], utc=True)
    data = {}
    for source, name in NWP_VARIABLES.items():
        key = f"{source}{suffix}"
        # Day 0 responses drop the suffix for the current run's own variables.
        values = hourly.get(key, hourly.get(source))
        data[name] = pd.Series(values, index=index, dtype="float64")
    df = pd.DataFrame(data)
    df["nwp_precip_mm"] = df["nwp_precip_mm"].shift(-1)
    df["nwp_precip_prob"] = df["nwp_precip_prob"].shift(-1)
    df.index.name = "time"
    return df
