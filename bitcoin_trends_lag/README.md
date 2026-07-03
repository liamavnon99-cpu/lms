# Bitcoin search interest vs. price: lead-lag pipeline

Downloads Google Trends search interest for "Bitcoin" (category = All, worldwide
plus several major markets) via `pytrends`, downloads matching-resolution BTC
price data, and tests whether one leads the other by minutes-to-hours, from
several independent angles: cross-correlation, Granger causality, directional
accuracy, spike-magnitude regression, and turning-point (inflection) matching.

## Network requirement

This needs outbound access to `trends.google.com` (via pytrends) and
`api.binance.com` (BTC price). **It cannot run inside a locked-down sandbox
that blocks those hosts** — this was built in exactly such an environment, so
none of the numbers you might see in a committed `output/` directory are from
a real run; they don't exist. Run it somewhere with normal internet access
(your laptop, a VM, a scheduled job, etc.).

## Why this is a *poll-and-accumulate* tool, not a one-shot download

Google Trends has no historical minute-level API. The only way to get
sub-daily resolution is its "real-time" windows (`now 4-H`, `now 1-d`,
`now 7-d`), and each one is renormalized to 0-100 independently every time you
ask for it — two windows fetched an hour apart are not on a comparable scale
by themselves. `src/fetch_trends.py` handles this by fetching a window,
comparing it against previously-stored data over their *overlap*, rescaling
the new window to match, and appending. Run `poll` on a schedule (cron, every
30-60 min) and a comparable multi-hour/day history builds up in `data/`.

This is also the practical "pytrends limit" you mentioned: Google throttles/
blocks an IP that requests too many geos back-to-back (429s). `REQUEST_DELAY_SEC`
in `src/config.py` (default 60s) is the delay between geos per poll; the
retry/backoff logic in `fetch_trends.fetch_window` handles the 429s that still
happen. Keep the `GEOS` list short (worldwide + a handful of countries) — each
additional geo is one more request per poll cycle, and Google's tolerance for
burst requests from a single IP is not generous.

## Usage

```bash
pip install -r requirements.txt

# run repeatedly (e.g. via cron every 30-60 min) to accumulate history:
python -m src.pipeline poll

# once you have a few hours of accumulated data, analyze it:
python -m src.pipeline analyze
```

`analyze` writes `output/summary.md` plus per-geo cross-correlation and
overlay plots, and prints the summary table to stdout.

## What "lead-lag" means here, and the five angles tested

All lags are reported in minutes; **positive lag = search interest leads
price** (interest at time *t* is being related to price at *t + lag*).

1. **Cross-correlation** (`lead_lag.cross_correlation`) — linear, signed
   relationship between search-interest changes and price log-returns at each
   lag in a symmetric window (default ±120 min).
2. **Granger causality** (`lead_lag.granger_causality`) — does trends' own
   past improve a prediction of price returns beyond price's own past, and
   vice versa? Run in both directions since Granger causality is not
   symmetric.
3. **Directional accuracy** (`lead_lag.directional_accuracy`) — does the
   *sign* of a trends move predict the sign of the subsequent price move,
   better than a coin flip (binomial test)?
4. **Magnitude regression** (`lead_lag.magnitude_regression`) — do *bigger*
   search-interest spikes (z-scored) precede *bigger* price log-return
   magnitudes, independent of direction?
5. **Turning-point matching** (`lead_lag.turning_point_lead_lag`) — do
   inflections (local peaks/troughs) in one series consistently precede
   inflections in the other by a stable offset? Includes a bootstrap
   (circular-shift) baseline match rate, since with sparse turning points a
   fair number of "matches" happen by pure chance.

Each geo (worldwide + each configured country) is run independently against
the same global BTC price series, so you can compare which markets' search
behavior (if any) leads price most.

## Statistical caveats baked into the code (read before trusting a number)

- **Multiple-comparison correction for cross-correlation is a global,
  max-statistic permutation test**, not a per-lag Bartlett band or a
  per-lag-then-FDR-corrected test. Scanning ~121-241 lags and reporting
  whichever one has the largest |correlation| means *some* lag will look
  good by pure chance unless you correct for the whole scan, not just the one
  lag you ended up reporting. `CrossCorrResult.best_p_value` is that
  corrected, family-wise number; the per-lag `p_value_pointwise`/`p_value_fdr`
  columns in `.table` are diagnostic/plotting aids only, not the number to
  quote.
- **Series are differenced/log-returned before testing** (`make_stationary`,
  `log_returns`) — Google Trends interest is a non-stationary level series and
  price is closer to a random walk; testing levels directly would find
  "relationships" that are really just two things trending over the sampled
  window.
- **Sparse-event caveat**: if search interest only moves in a handful of
  distinct spikes over your accumulated window, the family-wise permutation
  test above will (correctly) refuse to call a match "significant" even at
  fairly high raw correlation, because a coincidental alignment of a few
  events is genuinely not that improbable. This is not a bug to work around —
  it's telling you that you need more accumulated history (more independent
  confirming moves) before trusting a specific lag. See
  `tests/test_lead_lag.py` for a worked illustration of exactly this failure
  mode and how much signal it takes to clear the bar.
- Google Trends' real-time numbers are themselves a *sample* of actual search
  traffic (not a full census), so minute-level readings are noisier than the
  daily/weekly numbers most people are used to eyeballing.

## Layout

```
src/config.py        constants: geos, keyword, category, timeframes, rate limits
src/fetch_trends.py   pytrends downloader + overlap-rescale stitching + retry/backoff
src/fetch_prices.py   Binance 1-minute klines downloader
src/align.py          resample + align both series onto a common time grid
src/lead_lag.py       the five analysis angles described above
src/report.py         plots + markdown summary
src/pipeline.py       CLI: `poll` and `analyze`
tests/                synthetic-data tests proving the statistics recover a known lag
```

## Validating this without live data

Since this environment can't reach either data source, correctness was
validated on synthetic data with a known, injected lead-lag relationship
(`tests/test_lead_lag.py`, `tests/test_pipeline_integration.py`): search
interest is simulated as a random walk, price returns are constructed as a
function of the interest change some fixed number of minutes earlier plus
noise, and every analysis angle is checked to recover that lag/direction (and,
separately, to *not* falsely detect a relationship between independent
series). Run `pytest` to re-verify.
