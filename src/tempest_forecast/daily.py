"""7-day daily outlook from a Chronos-2 trained on a 7-day horizon with lead-matched NWP covariates.

The 24h model learned how far to trust a day-ahead NWP forecast. By day 5 the NWP is far worse, so reusing it
gives overconfident intervals; this model trains on the NWP skill it will actually see at each lead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .model import BASE_MODEL, CONTEXT_HOURS, QUANTILES, Forecast, Pipeline, build_input, predict_quantiles
from .nwp import LEAD_DAYS, NWP_COLUMNS

DAYS = 7
DAILY_DIR = Path("models/finetuned-daily")
ISSUE_HOUR = 12
# Local noon through the last hour of day 7; around DST the live horizon differs by an hour, which is fine.
HORIZON = 24 - ISSUE_HOUR - 1 + 24 * DAYS
# Hour h after the origin reads the day-ceil(h/24) archive, issued at or before the origin. The archive stops
# at day 7, so the last 11 hours reuse it: an NWP run up to 11h fresher than the origin, a small leak.
LEAD_INDEX = np.minimum(np.ceil(np.arange(1, HORIZON + 1) / 24), max(LEAD_DAYS)).astype(int) - 1
# A day needs this many observed hours before its high, low, or rain label counts as truth.
MIN_HOURS = 20
INTERVAL = {"q10": 0.1, "median": 0.5, "q90": 0.9}


def default_model() -> str | Path:
    """The fine-tuned 7-day checkpoint when present, otherwise the zero-shot Chronos-2 it is tuned from."""
    return DAILY_DIR if DAILY_DIR.exists() else BASE_MODEL


def horizon_hours(origin: pd.Timestamp, timezone: str) -> int:
    """Hourly rows after `origin` through the last hour of the 7th local day after it."""
    end = origin.tz_convert(timezone).normalize() + pd.DateOffset(days=DAYS + 1)
    return int((end - origin) / pd.Timedelta(hours=1)) - 1


def origins(hourly: pd.DataFrame, timezone: str, start: int, stop: int, hours: tuple[int, ...]) -> list[int]:
    """Row positions at the given local hours whose full `HORIZON` lies inside [start, stop)."""
    local_hour = hourly.index.tz_convert(timezone).hour
    return [int(o) for o in np.flatnonzero(np.isin(local_hour, hours)) if start <= o and o + HORIZON < stop]


def day_positions(index: pd.DatetimeIndex, timezone: str) -> dict[pd.Timestamp, np.ndarray]:
    """Positions of the first `DAYS` full local days in a forecast index; the origin's own day is skipped."""
    dates = index.tz_convert(timezone).normalize()
    origin_day = (index[0] - pd.Timedelta(hours=1)).tz_convert(timezone).normalize()
    days = [d for d in dates.unique() if d > origin_day][:DAYS]
    return {d: np.flatnonzero(dates == d) for d in days}


def summarize(fc: Forecast, timezone: str) -> pd.DataFrame:
    """Per-day high/low temperature and peak gust (SI) with 80% intervals.

    Hourly errors within a day are close to comonotone (a warm bias persists for hours), so the p-quantile of
    the daily max is taken as the max of the hourly p-quantiles. `backtest` checks the resulting coverage.
    """
    rows = {}
    for day, pos in day_positions(fc.index, timezone).items():
        temp = fc.quantiles["temperature_c"][:, pos]
        stats = {
            "high": temp.max(axis=1),
            "low": temp.min(axis=1),
            "gust": fc.quantiles["wind_gust_ms"][:, pos].max(axis=1),
        }
        rows[day] = {
            f"{name}_{col}": q[QUANTILES.index(level)]
            for name, q in stats.items()
            for col, level in INTERVAL.items()
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def window(hourly: pd.DataFrame, archives: np.ndarray, origin: int, context: int) -> pd.DataFrame:
    """`context` rows ending at `origin` plus `HORIZON` rows whose NWP is what was forecast at the origin.

    `archives` is `data.load_lead_archives(hourly.index)`.
    """
    rows = hourly.iloc[max(0, origin + 1 - context) : origin + 1 + HORIZON].copy()
    future = np.arange(origin + 1, origin + 1 + HORIZON)
    rows.iloc[-HORIZON:, rows.columns.get_indexer(NWP_COLUMNS)] = archives[LEAD_INDEX, future]
    return rows


def backtest(
    pipeline: Pipeline,
    hourly: pd.DataFrame,
    archives: np.ndarray,
    timezone: str,
    holdout_days: int,
) -> pd.DataFrame:
    """Score noon-origin 7-day outlooks in the holdout per lead day against the lead-matched raw NWP."""
    split = len(hourly) - holdout_days * 24
    windows = [
        window(hourly, archives, o, CONTEXT_HOURS)
        for o in origins(hourly, timezone, split, len(hourly), (ISSUE_HOUR,))
    ]
    if not windows:
        raise SystemExit("holdout is shorter than the 7-day horizon")
    preds = predict_quantiles(pipeline, [build_input(w, timezone, HORIZON) for w in windows])

    records = []
    for w, quantiles in zip(windows, preds, strict=True):
        future = w.iloc[-HORIZON:]
        forecast = summarize(Forecast(index=future.index, quantiles=quantiles), timezone)
        truth = _observed_days(future["temperature_c"], future["wind_gust_ms"], timezone)
        nwp = _observed_days(future["nwp_temperature_c"], future["nwp_gust_ms"], timezone)
        for lead, day in enumerate(forecast.index, 1):
            for var in ("high", "low", "gust"):
                y = truth.at[day, var]
                lo, med, hi = (forecast.at[day, f"{var}_{c}"] for c in INTERVAL)
                records.append(
                    {
                        "variable": var,
                        "lead_day": lead,
                        "error": abs(med - y),
                        "error_nwp": abs(nwp.at[day, var] - y),
                        "covered": float(lo <= y <= hi),
                        "width": hi - lo,
                        "ok": np.isfinite(y),
                    }
                )
    scored = pd.DataFrame(records)
    scored = scored[scored.pop("ok")]
    return scored.groupby(["variable", "lead_day"]).agg(
        mae=("error", "mean"),
        mae_nwp=("error_nwp", "mean"),
        # Nominal 80%; each cell has only ~20 days, so expect +-0.09 noise around an honest 0.80.
        coverage80=("covered", "mean"),
        width80=("width", "mean"),
        n=("error", "size"),
    )


def _observed_days(temp: pd.Series, gust: pd.Series, timezone: str) -> pd.DataFrame:
    """Daily high/low/peak gust of hourly series; NaN for days with too few observed hours."""
    rows = {}
    for day, pos in day_positions(temp.index, timezone).items():
        t, g = temp.iloc[pos], gust.iloc[pos]
        if t.count() < MIN_HOURS:
            rows[day] = {"high": np.nan, "low": np.nan, "gust": np.nan}
        else:
            rows[day] = {"high": t.max(), "low": t.min(), "gust": g.max()}
    return pd.DataFrame.from_dict(rows, orient="index")
