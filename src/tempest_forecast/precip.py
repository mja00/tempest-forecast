"""Calibrated 'any precipitation within N hours' probabilities from station-derived predictors.

A univariate forecaster reads rain as a spiky series and mostly extrapolates recent rain. Occurrence is better
treated as classification on the physical precursors a single station does observe: falling pressure, rising
humidity, shrinking dewpoint depression, wind shifts, and time of day/season.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import daily
from .data import RAIN_THRESHOLD_MM, time_covariates

MODEL_PATH = Path("models/precip.joblib")
DAILY_MODEL_PATH = Path("models/precip_daily.joblib")
LEADS = (1, 3, 6, 12, 24)


def features(hourly: pd.DataFrame, timezone: str) -> pd.DataFrame:
    h = hourly
    dewpoint = _dewpoint(h["temperature_c"], h["humidity_pct"])
    f = pd.DataFrame(index=h.index)
    for col in ("temperature_c", "humidity_pct", "pressure_mb", "wind_avg_ms", "wind_gust_ms"):
        f[col] = h[col]
    f["dewpoint_depression"] = h["temperature_c"] - dewpoint
    for lag in (1, 3, 6, 12):
        f[f"pressure_d{lag}h"] = h["pressure_mb"].diff(lag)
        f[f"humidity_d{lag}h"] = h["humidity_pct"].diff(lag)
    for lag in (3, 6):
        f[f"temperature_d{lag}h"] = h["temperature_c"].diff(lag)
        f[f"wind_d{lag}h"] = h["wind_avg_ms"].diff(lag)
    for window in (1, 3, 6, 24):
        f[f"rain_{window}h"] = h["rain_mm"].rolling(window, min_periods=1).sum()
    f["hours_since_rain"] = _hours_since(h["rain_mm"] > RAIN_THRESHOLD_MM)
    for name, values in time_covariates(h.index, timezone).items():
        f[name] = values
    # What the NWP model expects over each lead window, and how it has been doing lately at this station.
    for lead in LEADS:
        f[f"nwp_precip_sum_{lead}h"] = _forward(h["nwp_precip_mm"], lead, "sum")
        f[f"nwp_precip_prob_max_{lead}h"] = _forward(h["nwp_precip_prob"], lead, "max")
    for col in ("nwp_cape", "nwp_cloud_pct", "nwp_humidity_pct"):
        f[f"{col}_max_6h"] = _forward(h[col], 6, "max")
    f["nwp_pressure_d6h"] = h["nwp_pressure_msl"].shift(-6) - h["nwp_pressure_msl"]
    f["nwp_precip_bias_24h"] = (h["nwp_precip_mm"] - h["rain_mm"]).rolling(24, min_periods=6).mean()
    return f


def labels(hourly: pd.DataFrame) -> pd.DataFrame:
    """Origin t, lead N: 1 if any hour in (t, t+N] exceeds the threshold; NaN where the future is unknown."""
    wet = (hourly["rain_mm"] > RAIN_THRESHOLD_MM).astype(float)
    wet[hourly["rain_mm"].isna()] = np.nan
    out = pd.DataFrame(index=hourly.index)
    for lead in LEADS:
        future = _forward(wet, lead, "sum", complete=True)
        out[f"lead_{lead}h"] = (future > 0).astype(float).where(future.notna())
    return out


def _forward(series: pd.Series, hours: int, agg: str, complete: bool = False) -> pd.Series:
    """Aggregate over the next `hours` steps (t, t+hours], excluding the origin hour itself."""
    min_periods = hours if complete else 1
    rolled = getattr(series[::-1].rolling(hours, min_periods=min_periods), agg)()
    return rolled[::-1].shift(-1)


def train(
    hourly: pd.DataFrame, timezone: str, holdout_days: int
) -> dict[int, HistGradientBoostingClassifier]:
    train_part = hourly.iloc[: len(hourly) - holdout_days * 24] if holdout_days else hourly
    x = features(train_part, timezone)
    y = labels(train_part)
    models = {}
    for lead in LEADS:
        target = y[f"lead_{lead}h"]
        ok = target.notna()
        models[lead] = _classifier().fit(x[ok], target[ok])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(models, MODEL_PATH)
    return models


def load() -> dict[int, HistGradientBoostingClassifier]:
    if not MODEL_PATH.exists():
        raise SystemExit("no precipitation model; run `tempest train-precip` first")
    return joblib.load(MODEL_PATH)


def predict(models: dict, frame: pd.DataFrame, timezone: str, horizon: int) -> dict[int, float]:
    """`frame` is `data.extend_with_live_nwp` output; the origin is the last observed hour."""
    x = features(frame, timezone).iloc[[-horizon - 1]]
    probs = [float(models[lead].predict_proba(x)[0, 1]) for lead in LEADS]
    # A longer window contains the shorter one, so its probability cannot be lower; independent classifiers
    # do not know that.
    return dict(zip(LEADS, np.maximum.accumulate(probs).tolist(), strict=True))


def backtest(models: dict, hourly: pd.DataFrame, timezone: str, holdout_days: int) -> pd.DataFrame:
    """Brier score on every hourly holdout origin against the training-period climatological base rate."""
    split = len(hourly) - holdout_days * 24
    x = features(hourly, timezone)
    y = labels(hourly)
    y_train = y.iloc[:split]
    rows = []
    for lead in LEADS:
        col = f"lead_{lead}h"
        target = y[col].iloc[split:]
        ok = target.notna()
        prob = models[lead].predict_proba(x.iloc[split:][ok])[:, 1]
        truth = target[ok].to_numpy()
        base = y_train[col].mean()
        brier = ((prob - truth) ** 2).mean()
        brier_clim = ((base - truth) ** 2).mean()
        rows.append(
            {
                "lead": f"{lead}h",
                "rain_rate": truth.mean(),
                "brier": brier,
                "brier_climatology": brier_clim,
                # Fraction of climatology error removed; 0 is no skill, negative is worse than the base rate.
                "skill": 1 - brier / brier_clim,
                "n": len(truth),
            }
        )
    return pd.DataFrame(rows).set_index("lead")


def daily_features(future: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """One row per outlook day from the forecast rows' NWP columns (live run or lead-matched archive).

    Station state is left out: beyond a day ahead the NWP carries the signal, and one pooled model with the
    lead as a feature learns how that signal decays.
    """
    rows = {}
    for lead, (day, pos) in enumerate(daily.day_positions(future.index, timezone).items(), 1):
        f = future.iloc[pos]
        rows[day] = {
            "lead_day": lead,
            "nwp_precip_sum": f["nwp_precip_mm"].sum(),
            "nwp_precip_hours": (f["nwp_precip_mm"] > 0).sum(),
            "nwp_precip_prob_max": f["nwp_precip_prob"].max(),
            "nwp_precip_prob_mean": f["nwp_precip_prob"].mean(),
            "nwp_cape_max": f["nwp_cape"].max(),
            "nwp_cloud_mean": f["nwp_cloud_pct"].mean(),
            "nwp_humidity_max": f["nwp_humidity_pct"].max(),
            "nwp_pressure_min": f["nwp_pressure_msl"].min(),
            "nwp_pressure_range": f["nwp_pressure_msl"].max() - f["nwp_pressure_msl"].min(),
        }
    x = pd.DataFrame.from_dict(rows, orient="index")
    season = time_covariates(pd.DatetimeIndex(x.index), timezone)
    x["doy_sin"], x["doy_cos"] = season["doy_sin"], season["doy_cos"]
    return x


def daily_labels(future: pd.DataFrame, timezone: str) -> pd.Series:
    """1 if any hour of the local day exceeds the threshold; NaN when too few hours were observed."""
    out = {}
    for day, pos in daily.day_positions(future.index, timezone).items():
        rain = future["rain_mm"].iloc[pos]
        out[day] = float((rain > RAIN_THRESHOLD_MM).any()) if rain.count() >= daily.MIN_HOURS else np.nan
    return pd.Series(out)


def train_daily(
    hourly: pd.DataFrame, archives: np.ndarray, timezone: str, holdout_days: int
) -> HistGradientBoostingClassifier:
    x, y = _daily_samples(hourly, archives, timezone, 0, len(hourly) - holdout_days * 24)
    ok = y.notna()
    clf = _classifier().fit(x[ok], y[ok])
    DAILY_MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(clf, DAILY_MODEL_PATH)
    return clf


def load_daily() -> HistGradientBoostingClassifier:
    if not DAILY_MODEL_PATH.exists():
        raise SystemExit("no daily precipitation model; run `tempest train-precip` first")
    return joblib.load(DAILY_MODEL_PATH)


def predict_daily(clf: HistGradientBoostingClassifier, future: pd.DataFrame, timezone: str) -> pd.Series:
    """P(any precipitation) per outlook day; `future` is the live-NWP rows after the origin."""
    x = daily_features(future, timezone)
    return pd.Series(clf.predict_proba(x)[:, 1], index=x.index)


def backtest_daily(
    clf: HistGradientBoostingClassifier,
    hourly: pd.DataFrame,
    archives: np.ndarray,
    timezone: str,
    holdout_days: int,
) -> pd.DataFrame:
    """Brier score per lead day on noon holdout origins vs climatology and the raw NWP max probability."""
    split = len(hourly) - holdout_days * 24
    _, y_train = _daily_samples(hourly, archives, timezone, 0, split)
    x, y = _daily_samples(hourly, archives, timezone, split, len(hourly))
    ok = y.notna()
    x, y = x[ok], y[ok]
    prob = clf.predict_proba(x)[:, 1]
    base = y_train.mean()
    rows = []
    for lead in range(1, daily.DAYS + 1):
        at = (x["lead_day"] == lead).to_numpy()
        truth = y.to_numpy()[at]
        brier = ((prob[at] - truth) ** 2).mean()
        brier_clim = ((base - truth) ** 2).mean()
        rows.append(
            {
                "lead_day": lead,
                "rain_rate": truth.mean(),
                "brier": brier,
                "brier_nwp": ((x["nwp_precip_prob_max"].to_numpy()[at] / 100 - truth) ** 2).mean(),
                "brier_climatology": brier_clim,
                "skill": 1 - brier / brier_clim,
                "n": len(truth),
            }
        )
    return pd.DataFrame(rows).set_index("lead_day")


def _daily_samples(
    hourly: pd.DataFrame, archives: np.ndarray, timezone: str, start: int, stop: int
) -> tuple[pd.DataFrame, pd.Series]:
    xs, ys = [], []
    for o in daily.origins(hourly, timezone, start, stop, (daily.ISSUE_HOUR,)):
        future = daily.window(hourly, archives, o, context=0)
        xs.append(daily_features(future, timezone))
        ys.append(daily_labels(future, timezone))
    return pd.concat(xs), pd.concat(ys)


def _classifier() -> HistGradientBoostingClassifier:
    # Heavily regularized: with ~8k samples, deeper trees went overconfident at 12h/24h leads (negative
    # skill in one seasonal fold); this setting stayed positive everywhere and won at short leads too.
    return HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.03,
        max_leaf_nodes=7,
        min_samples_leaf=150,
        l2_regularization=5.0,
        random_state=0,
    )


def _dewpoint(temp_c: pd.Series, rh: pd.Series) -> pd.Series:
    # Magnus formula; accurate to ~0.1 C over ordinary surface conditions.
    a, b = 17.625, 243.04
    gamma = np.log(rh.clip(1, 100) / 100) + a * temp_c / (b + temp_c)
    return b * gamma / (a - gamma)


def _hours_since(event: pd.Series) -> pd.Series:
    idx = np.arange(len(event))
    last = pd.Series(np.where(event.to_numpy(), idx, np.nan), index=event.index).ffill()
    return (idx - last).clip(upper=24 * 7)
