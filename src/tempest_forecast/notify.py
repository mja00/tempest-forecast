"""Post forecasts and retrain summaries to a Discord webhook using Components v2."""

from __future__ import annotations

import json
import os

import httpx
import pandas as pd
from dotenv import load_dotenv

from . import chart
from .model import FORECAST_MODEL
from .report import DailyReport, Report

IS_COMPONENTS_V2 = 1 << 15
CONTAINER, TEXT, SEPARATOR, MEDIA_GALLERY = 17, 10, 14, 12
# Container accent: grey for dry, deepening blue as the 24h precipitation chance rises.
COLOR_DRY = 0x95A5A6
COLOR_WET = 0x3498DB
COLOR_RETRAIN = 0x2ECC71


def webhook_url() -> str:
    load_dotenv()
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        raise SystemExit("set DISCORD_WEBHOOK_URL in the environment or .env")
    return url


def post_forecast(report: Report) -> None:
    p24 = report.precip.get(24, 0.0)
    body = [
        _text(f"## {report.station.name} forecast\n-# Issued {report.issued:%A %B %-d, %-I:%M %p %Z}"),
        _separator(),
    ]
    if report.precip:
        chances = "  ".join(f"**{lead}h** {p:.0%}" for lead, p in report.precip.items())
        body.append(_text(f"**Chance of any precipitation within**\n{chances}"))
    else:
        body.append(_text("No precipitation model yet; run `tempest train-precip`."))
    body.append(_text(f"**Pressure (3h)** {report.pressure_change_inhg:+.2f} inHg, {report.pressure_label}"))
    body.append(_separator())
    body.append(
        {
            "type": MEDIA_GALLERY,
            "items": [{"media": {"url": "attachment://forecast.png"}, "description": "24h forecast chart"}],
        }
    )
    _send(
        _container(body, COLOR_WET if p24 >= 0.5 else COLOR_DRY),
        files={"files[0]": ("forecast.png", chart.render(report), "image/png")},
    )


def post_daily(report: DailyReport) -> None:
    d = report.display_days()
    lines = []
    for day, row in d.iterrows():
        head = f"**{day:%a %b %-d}**  {row.high_median:.0f}° / {row.low_median:.0f}°"
        if "precip" in d:
            head += f"  ·  {row.precip:.0%} precip"
        head += f"  ·  gusts {row.gust_median:.0f} mph"
        spread = f"high {row.high_q10:.0f}–{row.high_q90:.0f}°, low {row.low_q10:.0f}–{row.low_q90:.0f}°"
        lines.append(f"{head}\n-# {spread}")
    body = [
        _text(f"## {report.station.name} 7-day outlook\n-# Issued {report.issued:%A %B %-d, %-I:%M %p %Z}"),
        _separator(),
        _text("\n".join(lines)),
    ]
    wettest = 0.0
    if "precip" in d:
        wettest = d["precip"].max()
    else:
        body.append(_text("No daily precipitation model yet; run `tempest train-precip`."))
    _send(_container(body, COLOR_WET if wettest >= 0.5 else COLOR_DRY))


def post_retrain(
    precip_skill: pd.DataFrame,
    chronos_scores: pd.DataFrame,
    daily_precip_skill: pd.DataFrame,
    daily_scores: pd.DataFrame,
) -> None:
    skill = "\n".join(f"{lead:>3}  skill {row.skill:5.2f}" for lead, row in precip_skill.iterrows())
    mae = "\n".join(
        f"{name:<14} mae {row.mae:6.2f}  cov80 {row.coverage80:4.2f}"
        for name, row in chronos_scores.iterrows()
    )
    # Daily high/low MAE in °C with the raw lead-matched NWP in parentheses; 80% interval coverage high/low.
    outlook = ["day  high (nwp)   low (nwp)   cov80 hi/lo  precip skill"]
    for lead, p in daily_precip_skill.iterrows():
        hi, lo = daily_scores.loc[("high", lead)], daily_scores.loc[("low", lead)]
        outlook.append(
            f"{lead:>3}  {hi.mae:4.1f} ({hi.mae_nwp:3.1f})  {lo.mae:4.1f} ({lo.mae_nwp:3.1f})"
            f"   {hi.coverage80:.2f}/{lo.coverage80:.2f}   {p.skill:5.2f}"
        )
    body = [
        _text("## Monthly retrain complete"),
        _separator(),
        _text(f"**Precipitation skill, 30-day holdout**\n```\n{skill}\n```"),
        _text(f"**24h backtest, {FORECAST_MODEL} (SI units)**\n```\n{mae}\n```"),
        _text("**7-day outlook, noon origins**\n```\n" + "\n".join(outlook) + "\n```"),
    ]
    _send(_container(body, COLOR_RETRAIN))


def post_error(context: str, error: BaseException) -> None:
    detail = f"{type(error).__name__}: {error}"[:1800]
    _send(_container([_text(f"## tempest `{context}` failed\n```\n{detail}\n```")], 0xE74C3C))


def _text(content: str) -> dict:
    return {"type": TEXT, "content": content}


def _separator() -> dict:
    return {"type": SEPARATOR, "divider": True, "spacing": 1}


def _container(components: list[dict], accent: int) -> dict:
    return {
        "flags": IS_COMPONENTS_V2,
        "components": [{"type": CONTAINER, "accent_color": accent, "components": components}],
    }


def _send(payload: dict, files: dict | None = None) -> None:
    params = {"with_components": "true"}
    if files:
        # Attachments require multipart with the JSON body in `payload_json`.
        resp = httpx.post(
            webhook_url(),
            params=params,
            data={"payload_json": json.dumps(payload)},
            files=files,
            timeout=60.0,
        )
    else:
        resp = httpx.post(webhook_url(), params=params, json=payload, timeout=30.0)
    resp.raise_for_status()
