"""Local observation store and hourly feature construction."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from . import nwp
from .tempest import Station, TempestClient

DATA_DIR = Path("data")
RAW_PATH = DATA_DIR / "raw_minute.parquet"
STATION_PATH = DATA_DIR / "station.json"


@dataclass(frozen=True)
class Variable:
    name: str
    label: str
    agg: str
    # Everything is stored and modelled in SI; these convert for display only.
    unit: str
    to_display: Callable[[float], float]
    decimals: int
    # Clip forecasts to physical bounds; quantile regression happily emits negative rain.
    lower: float | None = None
    upper: float | None = None


def c_to_f(c: float) -> float:
    return c * 9 / 5 + 32


def ms_to_mph(ms: float) -> float:
    return ms * 2.23694


def hpa_to_inhg(hpa: float) -> float:
    return hpa * 0.0295300


def mm_to_in(mm: float) -> float:
    return mm / 25.4


VARIABLES: tuple[Variable, ...] = (
    Variable("temperature_c", "temp", "mean", "°F", c_to_f, 0),
    Variable("humidity_pct", "humidity", "mean", "%", lambda x: x, 0, 0.0, 100.0),
    Variable("pressure_mb", "pressure", "mean", "inHg", hpa_to_inhg, 2),
    Variable("wind_avg_ms", "wind", "mean", "mph", ms_to_mph, 0, 0.0),
    Variable("wind_gust_ms", "gust", "max", "mph", ms_to_mph, 0, 0.0),
    Variable("rain_mm", "rain", "sum", "in", mm_to_in, 2, 0.0),
)
VARIABLE_NAMES = [v.name for v in VARIABLES]
# Tempest's haptic sensor registers down to ~0.01 mm; anything above this in an hour is real precipitation.
RAIN_THRESHOLD_MM = 0.02


def load_settings() -> tuple[str, int]:
    load_dotenv()
    token = os.environ.get("TEMPEST_API_KEY")
    station_id = os.environ.get("TEMPEST_STATION_ID")
    if not token or not station_id:
        raise SystemExit("set TEMPEST_API_KEY and TEMPEST_STATION_ID in the environment or .env")
    return token, int(station_id)


def sync_observations(days: int, nwp_leads: tuple[int, ...] = nwp.LEAD_DAYS) -> tuple[Station, pd.DataFrame]:
    """Fetch history from the API, appending only what the local store lacks.

    Only training needs lead days beyond 1, so the frequent forecast jobs pass `nwp_leads=(1,)`.
    """
    token, station_id = load_settings()
    client = TempestClient(token)
    station = client.station(station_id)
    DATA_DIR.mkdir(exist_ok=True)
    STATION_PATH.write_text(pd.Series(station.__dict__).to_json())

    now = int(pd.Timestamp.now(tz="UTC").timestamp())
    existing = pd.read_parquet(RAW_PATH) if RAW_PATH.exists() else None
    if existing is not None and len(existing):
        start = int(existing.index.max().timestamp()) + 60
    else:
        start = now - days * 86400
    fresh = client.observations(station.device_id, start, now)
    if existing is not None:
        fresh = pd.concat([existing, fresh])
        fresh = fresh[~fresh.index.duplicated(keep="last")].sort_index()
    fresh.to_parquet(RAW_PATH)
    # Re-pull whole NWP archives each time: one request per lead, and late-arriving model runs get corrected.
    for lead in nwp_leads:
        nwp.fetch_history(
            station.latitude, station.longitude, fresh.index.min(), pd.Timestamp.now(tz="UTC"), lead
        )
    return station, fresh


def load_station() -> Station:
    if not STATION_PATH.exists():
        raise SystemExit("no station metadata; run `tempest fetch` first")
    return Station(**pd.read_json(STATION_PATH, typ="series").to_dict())


def load_hourly() -> pd.DataFrame:
    """Station observations at hourly resolution joined with the day-ahead NWP forecast for each hour."""
    if not RAW_PATH.exists():
        raise SystemExit("no observations; run `tempest fetch` first")
    hourly = to_hourly(pd.read_parquet(RAW_PATH))
    return hourly.join(nwp.load_history().reindex(hourly.index))


def extend_with_live_nwp(hourly: pd.DataFrame, station: Station, horizon: int) -> pd.DataFrame:
    """Append `horizon` future rows with NWP columns from the live model run; station columns stay NaN."""
    future_index = pd.date_range(hourly.index[-1] + pd.Timedelta(hours=1), periods=horizon, freq="1h")
    live = nwp.fetch_current(station.latitude, station.longitude, forecast_days=horizon // 24 + 2)
    live = live.reindex(future_index).ffill()
    if live.isna().any().any():
        raise SystemExit("live NWP run does not cover the forecast horizon; try again later")
    return pd.concat([hourly, live])


def load_lead_archives(index: pd.DatetimeIndex) -> np.ndarray:
    """NWP columns per lead day aligned to `index`: shape (lead days, len(index), NWP columns).

    Hourly `notify` refreshes only the day-1 archive. A stale longer-lead archive would leave the recent
    holdout with missing NWP that covariate interpolation silently flattens, so it is refused instead.
    """
    archives = [nwp.load_history(lead) for lead in nwp.LEAD_DAYS]
    stale = [lead for lead, a in zip(nwp.LEAD_DAYS, archives, strict=True) if a.index.max() < index[-1]]
    if stale:
        raise SystemExit(
            f"NWP archives for lead days {stale} end before the observations; run `tempest fetch`"
        )
    return np.stack([a.reindex(index)[nwp.NWP_COLUMNS].to_numpy() for a in archives])


def to_hourly(minute: pd.DataFrame) -> pd.DataFrame:
    """Aggregate minute rows to a gap-free hourly index; missing hours stay NaN, which Chronos masks."""
    agg = {v.name: v.agg for v in VARIABLES}
    hourly = minute.resample("1h").agg(agg)
    # The API returns 1-min or 5-min buckets depending on range, so judge completeness against a typical hour.
    counts = minute["temperature_c"].resample("1h").count()
    hourly[counts < counts.median() / 2] = float("nan")
    # Drop the in-progress newest hour; masked, it would leave the forecast origin with no current reading.
    step = minute.index[-10:].to_series().diff().median()
    complete_until = (minute.index.max() + step).floor("1h")
    full_index = pd.date_range(hourly.index.min(), complete_until, freq="1h", tz="UTC", inclusive="left")
    return hourly.reindex(full_index)


def time_covariates(index: pd.DatetimeIndex, timezone: str) -> dict[str, np.ndarray]:
    """Known-future covariates: diurnal and seasonal phase in the station's local time."""
    local = index.tz_convert(timezone)
    hour = (local.hour + local.minute / 60).to_numpy()
    doy = local.dayofyear.to_numpy()
    return {
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
    }
