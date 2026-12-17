"""Fine-tune Chronos-2 into the 7-day outlook model on this station's multivariate hourly history."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from chronos import Chronos2Pipeline

from . import daily
from .model import BASE_MODEL, load_pipeline, training_task

# Shorter windows than inference: 8192-step contexts at batch size 32 do not fit in 16 GB.
TRAIN_CONTEXT = 1024


def finetune_daily(
    hourly: pd.DataFrame,
    archives: np.ndarray,
    timezone: str,
    holdout_days: int,
    steps: int,
    lr: float,
    batch_size: int,
) -> None:
    """Fine-tune the base model on fixed 7-day windows whose future NWP is lead-matched to their origin.

    A single long series would give every sampled window the same day-1 NWP, so each origin is its own task.
    Origins every 6 local hours give ~4x the windows of noon alone; all futures end before the holdout.
    """
    split = len(hourly) - holdout_days * 24
    starts = daily.origins(hourly, timezone, TRAIN_CONTEXT - 1, split, (0, 6, 12, 18))
    if len(starts) < 120:
        raise SystemExit(f"need at least 30 days of 7-day training windows, have {len(starts) / 4:.0f}")
    tasks = [training_task(daily.window(hourly, archives, o, TRAIN_CONTEXT), timezone) for o in starts]
    # From the base model each time; starting from the last checkpoint would compound monthly retrains.
    _fit(
        tasks,
        daily.HORIZON,
        daily.DAILY_DIR,
        steps,
        lr,
        batch_size,
        load_pipeline(BASE_MODEL),
        # Each task is exactly context + horizon long, so this pins the forecast start to the task's origin.
        min_past=TRAIN_CONTEXT,
    )


def _fit(
    tasks: list[dict],
    horizon: int,
    out_dir: Path,
    steps: int,
    lr: float,
    batch_size: int,
    pipeline: Chronos2Pipeline,
    min_past: int | None = None,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tuned = pipeline.fit(
            tasks,
            prediction_length=horizon,
            context_length=TRAIN_CONTEXT,
            num_steps=steps,
            learning_rate=lr,
            batch_size=batch_size,
            output_dir=Path(tmp),
            logging_steps=50,
            min_past=min_past,
        )
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.parent.mkdir(exist_ok=True)
        tuned.save_pretrained(out_dir)
    print(f"saved fine-tuned model to {out_dir}")
