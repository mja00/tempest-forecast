"""WeatherFlow Tempest REST client: resolve the station's Tempest device and backfill minute observations."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
import pandas as pd

BASE_URL = "https://swd.weatherflow.com/swd/rest"
# The device observations endpoint serves 1-minute data for at most 5 days per request.
CHUNK_SECONDS = 5 * 86400

# obs_st layout indices we keep (see Tempest API docs).
OBS_ST_COLUMNS = {
    0: "epoch",
    2: "wind_avg_ms",
    3: "wind_gust_ms",
    6: "pressure_mb",
    7: "temperature_c",
    8: "humidity_pct",
    12: "rain_mm",
}


@dataclass(frozen=True)
class Station:
    station_id: int
    device_id: int
    name: str
    timezone: str
    latitude: float
    longitude: float


class TempestClient:
    def __init__(self, token: str, timeout: float = 30.0) -> None:
        self._client = httpx.Client(base_url=BASE_URL, params={"token": token}, timeout=timeout)

    def station(self, station_id: int) -> Station:
        payload = self._get("/stations")
        for st in payload.get("stations", []):
            if st["station_id"] != station_id:
                continue
            tempests = [d for d in st.get("devices", []) if d.get("device_type") == "ST"]
            if not tempests:
                raise RuntimeError(f"station {station_id} has no Tempest (ST) device")
            return Station(
                station_id=station_id,
                device_id=tempests[0]["device_id"],
                name=st.get("name", str(station_id)),
                timezone=st.get("timezone", "UTC"),
                latitude=st["latitude"],
                longitude=st["longitude"],
            )
        raise RuntimeError(f"station {station_id} not found for this token")

    def observations(self, device_id: int, start: int, end: int) -> pd.DataFrame:
        """Fetch minute observations in [start, end) epoch seconds, chunked to respect the API window."""
        frames = []
        chunk_start = start
        while chunk_start < end:
            chunk_end = min(chunk_start + CHUNK_SECONDS, end)
            payload = self._get(
                f"/observations/device/{device_id}",
                params={"time_start": chunk_start, "time_end": chunk_end},
            )
            rows = payload.get("obs") or []
            if rows:
                frames.append(_obs_st_frame(rows))
            chunk_start = chunk_end
            # Be polite to the shared API; a year of history is ~75 requests.
            time.sleep(0.2)
        if not frames:
            return _empty_frame()
        df = pd.concat(frames, ignore_index=True)
        df = df.drop_duplicates("time").sort_values("time").set_index("time")
        return df

    def _get(self, path: str, params: dict | None = None) -> dict:
        resp = self._client.get(path, params=params)
        resp.raise_for_status()
        payload = resp.json()
        status = payload.get("status", {})
        if status.get("status_code", 0) != 0:
            raise RuntimeError(f"Tempest API error: {status.get('status_message')}")
        return payload


def _obs_st_frame(rows: list[list]) -> pd.DataFrame:
    width = max(OBS_ST_COLUMNS) + 1
    if len(rows[0]) < width:
        raise RuntimeError(f"unexpected obs_st layout with {len(rows[0])} fields")
    data = {name: [row[idx] for row in rows] for idx, name in OBS_ST_COLUMNS.items()}
    df = pd.DataFrame(data, dtype="float64")
    df["time"] = pd.to_datetime(df.pop("epoch"), unit="s", utc=True)
    return df


def _empty_frame() -> pd.DataFrame:
    cols = [c for c in OBS_ST_COLUMNS.values() if c != "epoch"]
    return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="time", tz="UTC"))
