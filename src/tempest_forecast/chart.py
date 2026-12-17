"""Render the 24h forecast as a PNG styled for Discord's dark theme."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, StrMethodFormatter  # noqa: E402

from .data import VARIABLES  # noqa: E402
from .report import Report  # noqa: E402

BG = "#2B2D31"
FG = "#F2F3F5"
MUTED = "#949BA4"
GRID = "#3A3C42"
NIGHT = "#25262A"
CHIP = "#383A40"
RAIN = "#60A5FA"
HUMID = "#2DD4BF"
WIND = "#A78BFA"
GUST = "#F472B6"
PRESSURE = "#94A3B8"
# Colors are pinned to absolute °F so a cold day reads blue and a hot one red at a glance.
TEMP_CMAP = LinearSegmentedColormap.from_list(
    "temp", ["#818CF8", "#60A5FA", "#34D399", "#FBBF24", "#FB923C", "#F87171"]
)
TEMP_NORM = Normalize(20, 95)


def render(report: Report) -> bytes:
    by_name = {v.name: report.display_frame(v) for v in VARIABLES}
    idx = report.local_index
    x = idx.to_pydatetime()
    tz = report.station.timezone
    half_hour = pd.Timedelta(minutes=30)
    xlim = (idx[0] - half_hour, idx[-1] + half_hour)

    plt.rcParams.update(
        {
            "font.family": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"],
            "font.size": 11,
            "text.color": FG,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, (ax_t, ax_r, ax_w) = plt.subplots(
        3,
        1,
        figsize=(10, 10),
        sharex=True,
        facecolor=BG,
        gridspec_kw={"hspace": 0.32, "height_ratios": [3, 1.6, 1.8]},
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.08, right=0.92)
    night = _night_mask(xlim, report.station.latitude, report.station.longitude)
    for ax in (ax_t, ax_r, ax_w):
        ax.set_facecolor(BG)
        ax.fill_between(
            night.index,
            0,
            1,
            where=night.values,
            transform=ax.get_xaxis_transform(),
            color=NIGHT,
            linewidth=0,
            zorder=0,
        )
        ax.grid(True, axis="y", color=GRID, linewidth=0.8, linestyle=(0, (1, 3)))
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlim(*xlim)

    temp = by_name["temperature_c"]
    median = temp["median"].to_numpy()
    ax_t.fill_between(x, temp["q10"], temp["q90"], color=FG, alpha=0.06, linewidth=0, label="80% range")
    ax_t.fill_between(x, temp["q25"], temp["q75"], color=FG, alpha=0.10, linewidth=0, label="50% range")
    _gradient_line(ax_t, idx, median, linewidth=3.2)
    lo_pad = (temp["q90"].max() - temp["q10"].min()) * 0.18 + 1
    ax_t.set_ylim(temp["q10"].min() - lo_pad, temp["q90"].max() + lo_pad)
    for i, above in ((int(median.argmax()), True), (int(median.argmin()), False)):
        color = TEMP_CMAP(TEMP_NORM(median[i]))
        ax_t.scatter(x[i], median[i], s=70, color=color, edgecolor=BG, linewidth=2.5, zorder=5)
        ax_t.annotate(
            f"{median[i]:.0f}°",
            (x[i], median[i]),
            xytext=(0, 12 if above else -14),
            textcoords="offset points",
            ha="center",
            va="bottom" if above else "top",
            fontsize=13,
            fontweight="bold",
            color=color,
            zorder=6,
        )
    ax_t.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax_t.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}°"))
    _panel_title(ax_t, "Temperature", "°F")
    _legend(ax_t)

    rain = by_name["rain_mm"]
    humid = by_name["humidity_pct"]["median"].to_numpy()
    _gradient_fill(ax_r, idx, humid, HUMID, 0)
    ax_r.plot(x, humid, color=HUMID, linewidth=2, label="humidity")
    ax_r.set_ylim(0, 105)
    ax_r.set_yticks([0, 50, 100])
    ax_r.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    ax_r.tick_params(axis="y", colors=HUMID)
    # Rain lives on the twin so its bars draw over the humidity fill; ticks swap so rain stays on the left.
    ax_rain = ax_r.twinx()
    ax_rain.yaxis.tick_left()
    ax_r.yaxis.tick_right()
    ax_rain.tick_params(length=0, pad=6)
    for spine in ax_rain.spines.values():
        spine.set_visible(False)
    width = np.timedelta64(44, "m")
    ax_rain.bar(x, rain["q90"], width=width, color=RAIN, alpha=0.35, linewidth=0, label="rain, 90th pct")
    ax_rain.bar(x, rain["median"], width=width, color=RAIN, linewidth=0, label="rain, median")
    ax_rain.set_ylim(0, max(0.05, float(rain["q90"].max()) * 1.25))
    ax_rain.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax_rain.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    _panel_title(ax_r, "Rain & humidity", "in/hr")
    _legend(ax_rain, ax_r)

    wind = by_name["wind_avg_ms"]["median"].to_numpy()
    gust = by_name["wind_gust_ms"]["median"].to_numpy()
    _gradient_fill(ax_w, idx, wind, WIND, 0)
    ax_w.plot(x, wind, color=WIND, linewidth=2.4, label="wind")
    ax_w.plot(x, gust, color=GUST, linewidth=1.6, linestyle=(0, (4, 3)), label="gust")
    ax_w.set_ylim(0, max(5, float(gust.max()) * 1.3))
    ax_w.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax_p = ax_w.twinx()
    ax_p.plot(
        x,
        by_name["pressure_mb"]["median"],
        color=PRESSURE,
        linewidth=1.3,
        alpha=0.8,
        linestyle=(0, (1, 2)),
        label="pressure",
    )
    ax_p.tick_params(length=0, colors=PRESSURE, pad=6)
    ax_p.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax_p.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    for spine in ax_p.spines.values():
        spine.set_visible(False)
    _panel_title(ax_w, "Wind & pressure", "mph · inHg")
    _legend(ax_w, ax_p)

    ax_w.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3), tz=tz))
    ax_w.xaxis.set_major_formatter(mdates.DateFormatter("%-I %p", tz=tz))
    for day in pd.date_range(idx[0].normalize() + pd.Timedelta(days=1), idx[-1], freq="D"):
        ax_w.annotate(
            f"{day:%a}",
            (day, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -30),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
            color=FG,
        )

    _header(fig, report, median)
    if report.precip:
        _precip_chips(fig, report.precip)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=144, facecolor=BG, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)
    return buf.getvalue()


def _header(fig, report: Report, median: np.ndarray) -> None:
    fig.text(0.08, 0.945, report.station.name, fontsize=24, fontweight="bold", color=FG)
    fig.text(
        0.08,
        0.915,
        f"24-hour forecast · issued {report.issued:%a %b %-d, %-I:%M %p}",
        fontsize=11,
        color=MUTED,
    )
    stats = [
        ("HIGH", f"{median.max():.0f}°", TEMP_CMAP(TEMP_NORM(median.max()))),
        ("LOW", f"{median.min():.0f}°", TEMP_CMAP(TEMP_NORM(median.min()))),
        ("PRESSURE", report.pressure_label.capitalize(), PRESSURE),
    ]
    for i, (label, value, color) in enumerate(reversed(stats)):
        xpos = 0.92 - i * 0.14
        fig.text(xpos, 0.955, label, fontsize=8.5, color=MUTED, ha="right", fontweight="bold")
        fig.text(xpos, 0.915, value, fontsize=20, color=color, ha="right", fontweight="bold")
    fig.text(
        0.92, 0.898, f"{report.pressure_change_inhg:+.2f} inHg / 3h", fontsize=8.5, color=MUTED, ha="right"
    )


def _precip_chips(fig, precip: dict[int, float]) -> None:
    fig.text(0.08, 0.06, "CHANCE OF PRECIPITATION WITHIN", fontsize=8.5, color=MUTED, fontweight="bold")
    base, wet = np.array(to_rgb(CHIP)), np.array(to_rgb(RAIN))
    for i, (lead, p) in enumerate(precip.items()):
        # Chips tint toward blue as the chance rises so a wet outlook stands out without reading numbers.
        tint = base + (wet - base) * min(1.0, p * 1.5)
        fig.text(
            0.087 + i * 0.12,
            0.02,
            f"{lead}h   {p:.0%}",
            fontsize=11.5,
            fontweight="bold",
            color=FG,
            bbox={"boxstyle": "round,pad=0.55,rounding_size=0.8", "facecolor": tint, "linewidth": 0},
        )


def _panel_title(ax, title: str, unit: str) -> None:
    ax.set_title(f"{title.upper()}   {unit}", loc="left", fontsize=9.5, fontweight="bold", color=FG, pad=10)


def _legend(left, right=None) -> None:
    handles, labels = left.get_legend_handles_labels()
    if right is not None:
        more = right.get_legend_handles_labels()
        handles, labels = handles + more[0], labels + more[1]
    left.legend(
        handles,
        labels,
        loc="lower right",
        bbox_to_anchor=(1, 1),
        frameon=False,
        ncol=len(labels),
        fontsize=9,
        labelcolor=MUTED,
        handlelength=1.4,
        columnspacing=1.4,
        borderaxespad=0.3,
    )


def _gradient_line(ax, idx: pd.DatetimeIndex, y: np.ndarray, linewidth: float) -> None:
    xs = mdates.date2num(idx.to_pydatetime())
    # Densify so each segment's color blends smoothly instead of stepping hourly.
    fine = np.linspace(xs[0], xs[-1], len(xs) * 12)
    fy = np.interp(fine, xs, y)
    points = np.column_stack([fine, fy]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(
        segments, cmap=TEMP_CMAP, norm=TEMP_NORM, linewidth=linewidth, capstyle="round", zorder=4
    )
    lc.set_array((fy[:-1] + fy[1:]) / 2)
    ax.add_collection(lc)
    ax.plot([], [], color=TEMP_CMAP(TEMP_NORM(y.mean())), linewidth=linewidth, label="median")


def _gradient_fill(ax, idx: pd.DatetimeIndex, y: np.ndarray, color: str, baseline: float) -> None:
    xs = mdates.date2num(idx.to_pydatetime())
    top = float(y.max())
    rgba = np.zeros((256, 1, 4))
    rgba[..., :3] = to_rgb(color)
    rgba[..., 3] = np.linspace(0.0, 0.3, 256)[:, None]
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    im = ax.imshow(rgba, aspect="auto", origin="lower", extent=(xs[0], xs[-1], baseline, top), zorder=1)
    clip = ax.fill_between(idx.to_pydatetime(), y, baseline, color="none", linewidth=0)
    im.set_clip_path(clip.get_paths()[0], transform=ax.transData)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def _night_mask(xlim: tuple[pd.Timestamp, pd.Timestamp], lat: float, lon: float) -> pd.Series:
    """True where the sun is below the horizon, using NOAA's low-precision solar position equations."""
    t = pd.date_range(*xlim, freq="5min").tz_convert("UTC")
    hours = t.hour + t.minute / 60
    g = 2 * np.pi / 365 * (t.dayofyear - 1 + (hours - 12) / 24)
    decl = (
        0.006918
        - 0.399912 * np.cos(g)
        + 0.070257 * np.sin(g)
        - 0.006758 * np.cos(2 * g)
        + 0.000907 * np.sin(2 * g)
        - 0.002697 * np.cos(3 * g)
        + 0.00148 * np.sin(3 * g)
    )
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(g)
        - 0.032077 * np.sin(g)
        - 0.014615 * np.cos(2 * g)
        - 0.040849 * np.sin(2 * g)
    )
    hour_angle = np.radians((hours * 60 + eqtime + 4 * lon) / 4 - 180)
    phi = np.radians(lat)
    sin_elev = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle)
    return pd.Series(np.asarray(sin_elev) < 0, index=t.tz_convert(xlim[0].tz).to_pydatetime())
