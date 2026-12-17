"""launchd user agents for the hourly Discord forecast, the noon 7-day outlook, and the monthly retrain.

Jobs run through an interactive login zsh so the API key and webhook exported in ~/.zshrc are available
without copying secrets into the plist.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
from pathlib import Path

AGENTS_DIR = Path.home() / "Library" / "LaunchAgents"
LOG_DIR = Path("data/logs").resolve()
JOBS = {
    # Hourly at :05 so the top-of-hour observation bucket is complete before we fetch.
    "notify": {"Minute": 5},
    # Local noon, after the 12:05 hourly notify has finished writing the observation store it also syncs.
    "notify-daily": {"Hour": 12, "Minute": 15},
    # Retrain starts after the 04:05 notify has finished; it takes ~25 minutes and rewrites both checkpoints.
    "retrain": {"Day": 1, "Hour": 4, "Minute": 10},
}


def label(job: str) -> str:
    return f"com.tempest-forecast.{job}"


def plist_path(job: str) -> Path:
    return AGENTS_DIR / f"{label(job)}.plist"


def install() -> list[Path]:
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv not found on PATH")
    repo = Path.cwd().resolve()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    AGENTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for job, calendar in JOBS.items():
        spec = {
            "Label": label(job),
            "ProgramArguments": ["/bin/zsh", "-lic", f"cd {repo} && exec {uv} run tempest {job}"],
            "StartCalendarInterval": calendar,
            "StandardOutPath": str(LOG_DIR / f"{job}.log"),
            "StandardErrorPath": str(LOG_DIR / f"{job}.log"),
            "WorkingDirectory": str(repo),
        }
        path = plist_path(job)
        _bootout(path)
        path.write_bytes(plistlib.dumps(spec))
        subprocess.run(["launchctl", "bootstrap", _domain(), str(path)], check=True)
        paths.append(path)
    return paths


def uninstall() -> list[Path]:
    removed = []
    for job in JOBS:
        path = plist_path(job)
        if path.exists():
            _bootout(path)
            path.unlink()
            removed.append(path)
    return removed


def status() -> str:
    out = subprocess.run(["launchctl", "list"], capture_output=True, text=True, check=True).stdout
    lines = [line for line in out.splitlines() if "com.tempest-forecast" in line]
    if not lines:
        return "no tempest-forecast agents loaded"
    return "PID\tlast exit\tlabel\n" + "\n".join(lines)


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _bootout(path: Path) -> None:
    # Unloading something that is not loaded is not an error worth surfacing.
    subprocess.run(["launchctl", "bootout", _domain(), str(path)], capture_output=True)
