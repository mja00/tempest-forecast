"""Chronos forecasting: joint multivariate quantiles plus rain probabilities and pressure tendency.

The 24h forecast runs Chronos-3 small zero-shot; the 7-day model is a fine-tuned Chronos-2 (Chronos-3 cannot
be fine-tuned yet). Both go through the same input and output path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline, Chronos2Pipeline, Chronos3Pipeline

from .data import VARIABLE_NAMES, VARIABLES, Variable, time_covariates
from .nwp import NWP_COLUMNS

Pipeline = Chronos2Pipeline | Chronos3Pipeline

# Zero-shot, it beat the fine-tuned Chronos-2 on every 24h variable but pressure in the Dec 2026 backtest.
FORECAST_MODEL = "amazon/chronos-3-small"
# Starting point for fine-tuning the 7-day model.
BASE_MODEL = "amazon/chronos-2"
HORIZON = 24
# Chronos-2 accepts 8192 steps; a year of hourly data fits, so the model sees last year's season.
CONTEXT_HOURS = 8192
# Fine quantile grid so exceedance probabilities resolve to 1%, not the 10% steps of the default 9 levels.
QUANTILES = tuple(np.round(np.arange(0.01, 1.0, 0.01), 2).tolist())
MEDIAN = QUANTILES.index(0.5)


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_pipeline(path: str | Path = FORECAST_MODEL) -> Pipeline:
    """Load a checkpoint dir or Hugging Face id; the class (Chronos-2 or Chronos-3) comes from its config."""
    # Threaded loading can deadlock on the GIL (transformers 5.17, safetensors 0.8.0); small models load fast.
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    return BaseChronosPipeline.from_pretrained(str(path), device_map=device(), dtype=torch.float32)


@dataclass
class Forecast:
    index: pd.DatetimeIndex
    # variable name -> array of shape (len(QUANTILES), HORIZON)
    quantiles: dict[str, np.ndarray]

    def frame(self, name: str) -> pd.DataFrame:
        q = self.quantiles[name]
        cols = {"q10": 0.1, "q25": 0.25, "median": 0.5, "q75": 0.75, "q90": 0.9}
        return pd.DataFrame({c: q[QUANTILES.index(lvl)] for c, lvl in cols.items()}, index=self.index)


def build_input(frame: pd.DataFrame, timezone: str, horizon: int = HORIZON) -> dict:
    """One multivariate task from a frame whose last `horizon` rows are the future (targets NaN, NWP known).

    Covariates are the NWP day-ahead forecast plus diurnal/seasonal phase; the model learns the local bias.
    """
    past = frame.iloc[-(CONTEXT_HOURS + horizon) : -horizon]
    future = frame.iloc[-horizon:]
    return {
        "target": past[VARIABLE_NAMES].to_numpy(dtype=np.float32).T,
        "past_covariates": _covariates(past, timezone),
        "future_covariates": _covariates(future, timezone),
    }


def training_task(window: pd.DataFrame, timezone: str) -> dict:
    """One fit task spanning context and horizon; `fit` slices the future targets and covariates itself.

    Future covariate values are passed as None so Chronos-2 marks them known-future without us duplicating
    them; the values it trains on are whatever `window` holds in its tail (e.g. lead-matched NWP).
    """
    cov = _covariates(window, timezone)
    return {
        "target": window[VARIABLE_NAMES].to_numpy(dtype=np.float32).T,
        "past_covariates": cov,
        "future_covariates": dict.fromkeys(cov),
    }


def forecast(pipeline: Pipeline, frame: pd.DataFrame, timezone: str, horizon: int = HORIZON) -> Forecast:
    """`frame` is `data.extend_with_live_nwp` output: observations followed by `horizon` live-NWP rows."""
    task = build_input(frame, timezone, horizon)
    return Forecast(index=frame.index[-horizon:], quantiles=predict_quantiles(pipeline, [task])[0])


def _covariates(rows: pd.DataFrame, timezone: str) -> dict[str, np.ndarray]:
    cov = time_covariates(rows.index, timezone)
    # Covariates must be fully observed; the NWP archive has rare gaps and station history predates it.
    filled = rows[NWP_COLUMNS].interpolate(limit_direction="both")
    cov.update({c: filled[c].to_numpy(dtype=np.float32) for c in NWP_COLUMNS})
    return cov


def predict_quantiles(pipeline: Pipeline, tasks: list[dict]) -> list[dict[str, np.ndarray]]:
    """Run same-schema tasks; returns per-task {variable: (n_quantiles, horizon)}, physically clipped.

    Cross-learning stays off (Chronos-3 defaults it on): backtest origins share a batch, and a later origin's
    context holds an earlier origin's future, which would leak into its forecast.
    """
    horizon = len(next(iter(tasks[0]["future_covariates"].values())))
    quantiles, _ = pipeline.predict_quantiles(
        tasks, prediction_length=horizon, quantile_levels=list(QUANTILES), cross_learning=False
    )
    out = []
    for q in quantiles:
        arr = q.numpy().transpose(0, 2, 1)  # (n_variates, n_quantiles, horizon)
        out.append({v.name: clip_forecast(arr[i], v) for i, v in enumerate(VARIABLES)})
    return out


def exceedance_probability(quantiles: np.ndarray, threshold: float) -> np.ndarray:
    """P(X > threshold) per step, read off the predicted quantile function; saturates at the outer levels."""
    levels = np.asarray(QUANTILES)
    out = np.empty(quantiles.shape[-1])
    for t in range(quantiles.shape[-1]):
        values = quantiles[:, t]
        if values[-1] <= threshold:
            out[t] = 0.0
        elif values[0] > threshold:
            out[t] = 1.0
        else:
            out[t] = 1.0 - np.interp(threshold, values, levels)
    return out


def pressure_tendency(hourly: pd.DataFrame, fc: Forecast) -> tuple[float, str]:
    """3-hour pressure change (hPa) from last observation to forecast median, bucketed WMO-style."""
    last = hourly["pressure_mb"].dropna().iloc[-1]
    change = float(fc.quantiles["pressure_mb"][MEDIAN, 2] - last)
    if change >= 1.0:
        label = "rising"
    elif change <= -1.0:
        label = "falling"
    else:
        label = "steady"
    return change, label


def clip_forecast(q: np.ndarray, var: Variable) -> np.ndarray:
    if var.lower is not None or var.upper is not None:
        q = np.clip(q, var.lower, var.upper)
    # Quantile heads are trained independently and can cross slightly; enforce monotone levels.
    return np.maximum.accumulate(q, axis=0)


def _future_index(hourly: pd.DataFrame, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(hourly.index[-1] + pd.Timedelta(hours=1), periods=horizon, freq="1h")
