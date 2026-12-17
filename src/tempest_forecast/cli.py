"""CLI: fetch history, forecast the next 24h or 7 days, fine-tune, backtest, notify Discord, and schedule."""

from __future__ import annotations

import pandas as pd
import typer

from . import daily, data, evaluate, finetune, model, notify, precip, report, schedule

app = typer.Typer(no_args_is_help=True, add_completion=False)

# Settings shared by `finetune`, `finetune-daily`, `train-precip`, and the unattended `retrain`.
HOLDOUT_DAYS = 30
FINETUNE_STEPS = 400
FINETUNE_BATCH = 8


@app.command()
def fetch(
    days: int = typer.Option(365, help="History to backfill on first run; later runs only append."),
) -> None:
    """Pull station observations and the NWP archive into data/."""
    station, raw = data.sync_observations(days)
    hourly = data.to_hourly(raw)
    typer.echo(f"{station.name} (device {station.device_id}, {station.timezone})")
    typer.echo(
        f"{len(raw)} minute rows, {len(hourly)} hourly rows, {hourly.index.min()} to {hourly.index.max()}"
    )
    typer.echo(f"hourly completeness: {hourly['temperature_c'].notna().mean():.1%}")


@app.command()
def forecast(
    model_path: str | None = typer.Option(None, help="Checkpoint dir; default: fine-tuned if present."),
) -> None:
    """Forecast the next 24 hours with 80% intervals, precipitation probabilities, and pressure tendency."""
    rep = report.run(model_path)
    typer.echo(f"{rep.station.name}: forecast from {rep.issued:%Y-%m-%d %H:%M}")
    for line in rep.headline():
        typer.echo(line)
    typer.echo("values are median [10th, 90th percentile]")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        typer.echo(rep.full_table().to_string())


@app.command("daily")
def daily_cmd(
    model_path: str | None = typer.Option(None, help="Checkpoint dir; default: 7-day fine-tune if present."),
) -> None:
    """Forecast daily high, low, peak gust, and precipitation chance for the next 7 days."""
    rep = report.run_daily(model_path)
    typer.echo(f"{rep.station.name}: 7-day outlook from {rep.issued:%Y-%m-%d %H:%M}")
    typer.echo("values are median [10th, 90th percentile]")
    typer.echo(rep.table().to_string())


@app.command("notify")
def notify_cmd() -> None:
    """Fetch the latest observations, forecast, and post to the Discord webhook. Failures are posted too."""
    try:
        data.sync_observations(days=365, nwp_leads=(1,))
        notify.post_forecast(report.run())
    except Exception as exc:
        notify.post_error("notify", exc)
        raise


@app.command("notify-daily")
def notify_daily_cmd() -> None:
    """Fetch the latest observations and post the 7-day outlook to the Discord webhook."""
    try:
        data.sync_observations(days=365, nwp_leads=(1,))
        notify.post_daily(report.run_daily())
    except Exception as exc:
        notify.post_error("notify-daily", exc)
        raise


@app.command("finetune")
def finetune_cmd(
    steps: int = typer.Option(FINETUNE_STEPS),
    holdout_days: int = typer.Option(
        HOLDOUT_DAYS, help="Trailing days excluded from training so `evaluate` stays honest."
    ),
    lr: float = typer.Option(1e-6, help="Chronos-2 default for full fine-tuning."),
    batch_size: int = typer.Option(FINETUNE_BATCH),
) -> None:
    """Fine-tune Chronos-2 on this station's history into models/finetuned."""
    station = data.load_station()
    finetune.finetune(data.load_hourly(), station.timezone, holdout_days, steps, lr, batch_size)


@app.command("finetune-daily")
def finetune_daily_cmd(
    steps: int = typer.Option(FINETUNE_STEPS),
    holdout_days: int = typer.Option(
        HOLDOUT_DAYS, help="Trailing days excluded from training so `evaluate-daily` stays honest."
    ),
    lr: float = typer.Option(1e-6, help="Chronos-2 default for full fine-tuning."),
    batch_size: int = typer.Option(FINETUNE_BATCH),
) -> None:
    """Fine-tune Chronos-2 on 7-day windows with lead-matched NWP into models/finetuned-daily."""
    station = data.load_station()
    hourly = data.load_hourly()
    archives = data.load_lead_archives(hourly.index)
    finetune.finetune_daily(hourly, archives, station.timezone, holdout_days, steps, lr, batch_size)


@app.command("evaluate")
def evaluate_cmd(
    holdout_days: int = typer.Option(HOLDOUT_DAYS),
    model_path: str | None = typer.Option(None, help="Checkpoint dir; default: fine-tuned if present."),
) -> None:
    """Backtest on the trailing holdout: MAE vs naive baselines, 80% interval coverage, rain Brier score."""
    station = data.load_station()
    pipeline = model.load_pipeline(model_path)
    result = evaluate.backtest(pipeline, data.load_hourly(), station.timezone, holdout_days)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        typer.echo(result.to_string())


@app.command("evaluate-daily")
def evaluate_daily_cmd(
    holdout_days: int = typer.Option(HOLDOUT_DAYS),
    model_path: str | None = typer.Option(None, help="Checkpoint dir; default: 7-day fine-tune if present."),
) -> None:
    """Backtest noon 7-day outlooks: daily high/low/gust MAE vs raw NWP and 80% coverage, per lead day."""
    station = data.load_station()
    hourly = data.load_hourly()
    pipeline = model.load_pipeline(model_path, daily.DAILY_DIR)
    result = daily.backtest(
        pipeline, hourly, data.load_lead_archives(hourly.index), station.timezone, holdout_days
    )
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        typer.echo(result.to_string())


@app.command("train-precip")
def train_precip(
    holdout_days: int = typer.Option(
        HOLDOUT_DAYS, help="Trailing days excluded from training and used for the report."
    ),
) -> None:
    """Train the hourly and daily precipitation classifiers and report their skill on the holdout."""
    station = data.load_station()
    hourly = data.load_hourly()
    archives = data.load_lead_archives(hourly.index)
    models = precip.train(hourly, station.timezone, holdout_days)
    clf = precip.train_daily(hourly, archives, station.timezone, holdout_days)
    with pd.option_context("display.float_format", "{:.3f}".format):
        typer.echo(precip.backtest(models, hourly, station.timezone, holdout_days).to_string())
        typer.echo(precip.backtest_daily(clf, hourly, archives, station.timezone, holdout_days).to_string())


@app.command()
def retrain() -> None:
    """Unattended monthly job: fetch, retrain all four models, backtest, and post the scores to Discord."""
    try:
        station, _ = data.sync_observations(days=365)
        tz = station.timezone
        hourly = data.load_hourly()
        archives = data.load_lead_archives(hourly.index)
        models = precip.train(hourly, tz, HOLDOUT_DAYS)
        skill = precip.backtest(models, hourly, tz, HOLDOUT_DAYS)
        clf = precip.train_daily(hourly, archives, tz, HOLDOUT_DAYS)
        daily_skill = precip.backtest_daily(clf, hourly, archives, tz, HOLDOUT_DAYS)
        finetune.finetune(hourly, tz, HOLDOUT_DAYS, FINETUNE_STEPS, 1e-6, FINETUNE_BATCH)
        scores = evaluate.backtest(model.load_pipeline(), hourly, tz, HOLDOUT_DAYS)
        finetune.finetune_daily(hourly, archives, tz, HOLDOUT_DAYS, FINETUNE_STEPS, 1e-6, FINETUNE_BATCH)
        pipeline = model.load_pipeline(finetuned=daily.DAILY_DIR)
        daily_scores = daily.backtest(pipeline, hourly, archives, tz, HOLDOUT_DAYS)
        notify.post_retrain(skill, scores, daily_skill, daily_scores)
    except Exception as exc:
        notify.post_error("retrain", exc)
        raise


@app.command("schedule")
def schedule_cmd(
    action: str = typer.Argument("install", help="install | uninstall | status"),
) -> None:
    """Manage the launchd agents: hourly `notify`, daily `notify-daily` at noon, monthly `retrain`."""
    if action == "install":
        for path in schedule.install():
            typer.echo(f"loaded {path}")
    elif action == "uninstall":
        for path in schedule.uninstall():
            typer.echo(f"removed {path}")
    elif action == "status":
        typer.echo(schedule.status())
    else:
        raise typer.BadParameter("action must be install, uninstall, or status")
