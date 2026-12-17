"""Run the full forecast and render it for the terminal or Discord. Display units are US; storage is SI."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import daily, data, model, precip
from .data import hpa_to_inhg
from .tempest import Station


@dataclass
class Report:
    station: Station
    issued: pd.Timestamp
    forecast: model.Forecast
    # lead hours -> probability; empty until `train-precip` has run
    precip: dict[int, float]
    pressure_change_hpa: float
    pressure_label: str

    @property
    def local_index(self) -> pd.DatetimeIndex:
        return self.forecast.index.tz_convert(self.station.timezone)

    @property
    def pressure_change_inhg(self) -> float:
        return hpa_to_inhg(self.pressure_change_hpa)

    def headline(self) -> list[str]:
        lines = [f"pressure tendency (3h): {self.pressure_change_inhg:+.2f} inHg, {self.pressure_label}"]
        if self.precip:
            outlook = ", ".join(f"{lead}h {p:.0%}" for lead, p in self.precip.items())
            lines.insert(0, f"chance of any precipitation within: {outlook}")
        else:
            lines.insert(0, "no precipitation model yet; run `tempest train-precip`")
        return lines

    def display_frame(self, var: data.Variable) -> pd.DataFrame:
        return self.forecast.frame(var.name).map(var.to_display)

    def full_table(self) -> pd.DataFrame:
        table = pd.DataFrame(index=self.local_index.strftime("%a %I %p"))
        for var in data.VARIABLES:
            f = self.display_frame(var)
            d = var.decimals
            table[f"{var.label} ({var.unit})"] = [
                f"{m:7.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
                for m, lo, hi in zip(f["median"], f["q10"], f["q90"], strict=True)
            ]
        return table


def run(model_path: str | None = None) -> Report:
    station = data.load_station()
    hourly = data.load_hourly()
    frame = data.extend_with_live_nwp(hourly, station, model.HORIZON)
    fc = model.forecast(model.load_pipeline(model_path or model.FORECAST_MODEL), frame, station.timezone)
    probs = {}
    if precip.MODEL_PATH.exists():
        probs = precip.predict(precip.load(), frame, station.timezone, model.HORIZON)
    change, label = model.pressure_tendency(hourly, fc)
    return Report(
        station=station,
        issued=_observed_through(hourly, station.timezone),
        forecast=fc,
        precip=probs,
        pressure_change_hpa=change,
        pressure_label=label,
    )


_BY_NAME = {v.name: v for v in data.VARIABLES}
DAILY_STATS = {
    "high": _BY_NAME["temperature_c"],
    "low": _BY_NAME["temperature_c"],
    "gust": _BY_NAME["wind_gust_ms"],
}


@dataclass
class DailyReport:
    station: Station
    issued: pd.Timestamp
    # One row per local day: {high,low,gust}_{q10,median,q90} SI, plus `precip` once `train-precip` has run.
    days: pd.DataFrame

    def display_days(self) -> pd.DataFrame:
        out = self.days.copy()
        for stat, var in DAILY_STATS.items():
            cols = [f"{stat}_{c}" for c in daily.INTERVAL]
            out[cols] = out[cols].map(var.to_display)
        return out

    def table(self) -> pd.DataFrame:
        d = self.display_days()
        table = pd.DataFrame(index=d.index.strftime("%a %b %-d"))
        for stat, var in DAILY_STATS.items():
            table[f"{stat} ({var.unit})"] = [
                f"{m:3.0f} [{lo:.0f}, {hi:.0f}]"
                for m, lo, hi in zip(d[f"{stat}_median"], d[f"{stat}_q10"], d[f"{stat}_q90"], strict=True)
            ]
        if "precip" in d:
            table["precip"] = [f"{p:.0%}" for p in d["precip"]]
        return table


def run_daily(model_path: str | None = None) -> DailyReport:
    station = data.load_station()
    hourly = data.load_hourly()
    horizon = daily.horizon_hours(hourly.index[-1], station.timezone)
    frame = data.extend_with_live_nwp(hourly, station, horizon)
    pipeline = model.load_pipeline(model_path or daily.default_model())
    fc = model.forecast(pipeline, frame, station.timezone, horizon)
    days = daily.summarize(fc, station.timezone)
    if precip.DAILY_MODEL_PATH.exists():
        days["precip"] = precip.predict_daily(precip.load_daily(), frame.iloc[-horizon:], station.timezone)
    return DailyReport(station=station, issued=_observed_through(hourly, station.timezone), days=days)


def _observed_through(hourly: pd.DataFrame, timezone: str) -> pd.Timestamp:
    # Rows are labelled by hour start, so the last complete hour's data runs until one hour after its label.
    return (hourly.index[-1] + pd.Timedelta(hours=1)).tz_convert(timezone)
