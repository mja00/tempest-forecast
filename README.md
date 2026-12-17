# tempest-forecast

Probabilistic 24-hour forecast and 7-day daily outlook for a single Tempest weather station, running locally on
an M-series Mac.

Inputs: your station's history plus the numerical weather model for your coordinates (Open-Meteo, free, no
key). The models learn how the global forecast maps onto your specific spot.

- **Chronos-3 small** (`amazon/chronos-3-small`, 156M params, Apache-2.0) forecasts the next 24 hours of
  temperature, humidity, pressure, wind and rain amount jointly as one multivariate series. The NWP forecast
  plus hour-of-day and season are fed as known-future covariates, so it acts as a local bias correction. Every
  value comes with an 80% interval from its quantile heads. It runs zero-shot: on a 30-day backtest it beat a
  Chronos-2 fine-tuned on this station for every variable except pressure (a tie).
- **Precipitation classifier** (gradient boosting, scikit-learn) answers "any precipitation within the next
  1/3/6/12/24 hours?" by fusing the NWP precipitation forecast with what the station observes right now
  (pressure tendency, humidity and dewpoint-depression trends, recent rain, how the NWP has been biased lately).
- **7-day outlook**: a fine-tuned Chronos-2 checkpoint (`models/finetuned-daily`) forecasts 179 hours from
  local noon and is summarised into daily high, low, and peak gust with 80% intervals. It is fine-tuned on 7-day
  windows whose NWP covariates are lead-matched (see below), so it learns how little to trust a day-5 NWP
  instead of a day-ahead one. A daily precipitation classifier gives
  "any precipitation that day" for each of the 7 days from the NWP forecast for that day and the lead time.

## Setup

```sh
uv sync
cp .env.example .env              # then fill in your token, station ID, and (optionally) Discord webhook
```

`TEMPEST_API_KEY` is a personal access token from tempestwx.com (Settings → Data Authorizations); it can also be
exported from your shell profile instead. `DISCORD_WEBHOOK_URL` is only needed for the `notify*` and `retrain`
commands.

## Usage

```sh
uv run tempest fetch              # station history (365 days first run, then incremental) + NWP archives
uv run tempest train-precip       # trains both precipitation classifiers, prints holdout skill (seconds)
uv run tempest forecast           # next 24h, local time
uv run tempest daily              # next 7 days: high, low, gust, precipitation chance
uv run tempest evaluate           # Chronos backtest on the trailing holdout
uv run tempest evaluate-daily     # 7-day backtest per lead day vs the raw NWP
uv run tempest finetune-daily     # fine-tune Chronos-2 into the 7-day checkpoint (excludes the holdout)
```

`forecast` and `evaluate` use `amazon/chronos-3-small`; `daily` and `evaluate-daily` use
`models/finetuned-daily` when it exists, otherwise zero-shot `amazon/chronos-2`. Pass `--model-path` (a
checkpoint dir or Hugging Face id, e.g. `amazon/chronos-3-base`) to compare. Output is in US units (°F, mph,
inHg, in); everything is stored and modelled in SI.

The hourly `notify` job only refreshes the day-1 NWP archive. `evaluate-daily`, `train-precip` and
`finetune-daily` need all seven lead days current and stop with a hint otherwise; run `tempest fetch` first.

## Discord and scheduling

```sh
uv run tempest notify             # fetch, forecast, post a Components v2 message with a chart image
uv run tempest notify-daily       # fetch, post the 7-day outlook
uv run tempest retrain            # fetch, retrain all models, backtest, post the scores
uv run tempest schedule install   # launchd: notify hourly at :05, notify-daily at 12:15, retrain the 1st 04:10
uv run tempest schedule status
uv run tempest schedule uninstall
```

The agents run `/bin/zsh -lic` so exports in `~/.zshrc` apply; no secrets are copied into the plists. Logs land
in `data/logs/`. Failures in any job are posted to the same webhook.

## No leakage by construction

Training and backtests use Open-Meteo's Previous Runs archive: for every hour, what the model predicted N days
before that hour (`_previous_dayN`). The 24h models use day 1, so a feature at origin t only contains forecasts
issued before t. The 7-day model and daily classifier read hour h after the origin from day ceil(h/24), so each
lead sees the NWP skill it will really have. The archive stops at day 7, so the last 11 hours of the 179-hour
horizon reuse it: an NWP run up to 11 hours fresher than the origin, a small, documented exception. The live
forecast uses the current run (`_previous_day0`), which is fresher than what the models trained on; the
reported skill is therefore a floor, not a ceiling.

## Reading the confidence

`train-precip` prints, per lead, the Brier score against the climatological base rate and the resulting skill
(fraction of climatology's error removed; 0 is no skill). With a year of history expect roughly 0.45 at 1h
rising to 0.6 at 24h; the classifier beats the raw NWP precipitation probability at every lead.

`evaluate` reports, per variable, the median MAE against two naive baselines (persistence, same hour yesterday),
the empirical coverage of the nominal 80% interval, and the mean interval width. Coverage near 0.80 means the
intervals are honest.

`train-precip` also prints the daily classifier per lead day, with the raw NWP's max hourly probability as a
second baseline. In year-round cross-validation it beat the raw NWP at every lead, skill ~0.5 on day 1 falling
to ~0.2 on day 7.

`evaluate-daily` scores noon outlooks per lead day: daily high/low/gust MAE against the lead-matched raw NWP,
80% coverage, and width. On a 90-day holdout the 7-day model beat the 24h model stretched to 7 days on lows
(MAE 1.8 vs 2.4 °C, coverage 0.83 vs 0.58) and slightly beat the raw NWP there; the raw NWP remained a bit better
on highs (2.0 vs 2.25 °C). A 30-day holdout gives only ~22 days per lead, so treat single cells as noisy.

## Notes

- The Tempest API serves 5-minute buckets for range queries; hours with under half the typical report count
  are treated as missing and masked, not imputed.
- Rain threshold for "any precipitation" is 0.02 mm/h; the haptic sensor registers down to ~0.01 mm.
- Wind is the one variable the NWP does not help with; a 10 m gridpoint wind says little about a specific
  backyard. Expect wind skill to stay modest.
- `retrain` (monthly when scheduled) refits the classifiers and the 7-day model as history grows; all exclude
  the trailing holdout so the printed skill stays honest.

## License

MIT; see [LICENSE](LICENSE). Chronos-2 and Chronos-3 weights are Apache-2.0 and are downloaded from Hugging
Face, not distributed here.
