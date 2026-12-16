# Market inputs

[market.py](../../market.py) reads two files from this folder by default. Pass `--quotes` and `--settlements` to read them from elsewhere. Both come from the public Kalshi trade API. Market data needs no API key. See [MARKET.md](../../MARKET.md) for the plan.

## quotes.csv.gz

One row per bin per hourly candle, for every KXHIGHTSFO event from open to close.

| Column | Required | Meaning | Kalshi field |
|---|:-:|---|---|
| `date` | yes | Event date, `YYYY-MM-DD`, Pacific | Event ticker suffix: `KXHIGHTSFO-26DEC12` is 2026-12-12 |
| `ts_utc` | yes | End of the candle, ISO 8601 UTC | Candle `end_period_ts` (Unix seconds) |
| `ticker` | yes | Market ticker | Market `ticker` |
| `strike_type` | yes | `less`, `between` or `greater` | Market `strike_type` |
| `floor_strike` | yes | As published. Blank for `less` | Market `floor_strike` |
| `cap_strike` | yes | As published. Blank for `greater` | Market `cap_strike` |
| `yes_bid` | yes | Best YES bid at candle end, dollars 0–1. Blank if none | Candle `yes_bid.close_dollars` |
| `yes_ask` | yes | Best YES ask at candle end, dollars 0–1. Blank if none | Candle `yes_ask.close_dollars` |
| `last_price` | no | Last trade price, dollars | Candle `price.close_dollars` |
| `volume` | no | Contracts traded in the candle | Candle `volume_fp` |
| `open_interest` | no | Open interest at candle end | Candle `open_interest_fp` |

Strike conventions: `less` with cap 55 is "54° or below". `between` with floor 57 and cap 58 is "57° to 58°". `greater` with floor 62 is "63° or above".

Save candles as returned. `market.load()` carries each bin's last quote forward through hours without a candle and marks those rows `filled`. On December 12–14, 33 of 720 bin-hours needed filling.

## settlements.csv

One row per event.

| Column | Required | Meaning | Kalshi field |
|---|:-:|---|---|
| `date` | yes | Event date, as above | |
| `settled_f` | yes | Settled high, °F. Blank until settled | Market `expiration_value` |
| `settled_ts_utc` | yes | When the result was published, ISO 8601 UTC | Market `settlement_ts` |

`settled_ts_utc` decides when a day's result may enter history features. Do not substitute the close time.

## Example rows

```
date,ts_utc,ticker,strike_type,floor_strike,cap_strike,yes_bid,yes_ask,last_price,volume,open_interest
2026-12-12,2026-12-11T16:00:00+00:00,KXHIGHTSFO-26DEC12-T55,less,,55.0,0.0100,0.0400,0.0800,12.00,12.00
```

```
date,settled_f,settled_ts_utc
2026-12-12,57.00,2026-12-13T15:06:55.380084Z
```

## Collection notes

Base URL `https://api.elections.kalshi.com/trade-api/v2/`.

1. **Events.** `GET events?series_ticker=KXHIGHTSFO&limit=200`, following `cursor` until it is empty. The first event is `KXHIGHTSFO-26JAN14`.
2. **Markets.** `GET markets?event_ticker=<event>` gives each bin's strikes, `open_time` and `close_time`. Once settled, `GET markets/<ticker>` adds `expiration_value` and `settlement_ts`.
3. **Hourly candles.** `GET series/KXHIGHTSFO/markets/<ticker>/candlesticks?start_ts=<open>&end_ts=<close>&period_interval=60`, with Unix-second times.
4. **Rate limits.** Responses of 429 arrive quickly. About one request per 1.5 seconds with backoff worked in December 2026. A full history is roughly 2,000 candle requests.
5. **Optional trades.** `GET markets/trades?ticker=<ticker>&limit=1000`, with cursor paging, timestamps each fill. Useful for studying repricing such as December 14.

Candle bid and ask closes show price but not size. Kalshi's settlement source changed on August 14, 2026. `market.py` labels events from that date as `TWC` and earlier ones as `NWS`.

For step 2 of the plan, extend `data/guidance.csv` and `data/reports.csv.gz` through 2026 from the same IEM sources described in [data/README.md](../README.md).
