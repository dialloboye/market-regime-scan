# Market Regime Scan — the look-elsewhere effect in finance

Detecting volatility regime changes in 25 years of multi-asset data — with the
multiple-testing honesty of a particle-physics bump hunt.

> **The premise.** Scan enough windows and you will always find a "significant"
> regime change, exactly as a mass-spectrum scan always contains a local 3σ bump.
> Physics solved this decades ago: report *global* significance, corrected for the
> trial factor (the look-elsewhere effect). Quantitative finance suffers the same
> disease under other names — backtest overfitting, p-hacked signals — and this
> project applies the physics discipline to market regime detection.

## Results (snapshot)

*To be filled by `notebooks/02_scan.py`.*

| Question | Answer |
|---|---|
| Local "3σ" excesses found in the scan | – |
| Expected under pure noise (trial factor) | – |
| Breaks surviving at global 3σ | – |
| Do survivors match 2008 / COVID / 2022? | – |

## Methodology

1. **Data** — daily adjusted closes via yfinance: S&P 500, 9 sector ETFs, long
   bonds (TLT), gold (GLD); 2000–2026. Log-returns.
2. **Scan statistic** — at each date, a variance-ratio test between adjacent
   before/after windows (default 60 trading days each): the time-axis analogue
   of a sliding signal region against a sideband.
3. **Local significance** — p-value of each window's statistic *as if it were
   the only test* (what naive analysis reports).
4. **Global significance** — null distribution of the *maximum* statistic over
   the full scan, from a stationary block bootstrap that preserves
   autocorrelation and fat tails. The ratio of thresholds is the trial factor.
5. **Validation** — surviving breaks vs. known events: GFC (2008), COVID
   (Feb–Mar 2020), the 2022 rate shock.

## Limitations (read this first)

- Detection is retrospective, not predictive: a break is visible only once the
  "after" window has elapsed. This is a study of statistical honesty, not a
  trading signal.
- The variance-ratio statistic targets volatility regimes; mean-shift and
  correlation-regime breaks need different statistics (future work).
- Block bootstrap preserves short-range dependence but not long-memory effects;
  global p-values are approximate.

## Project structure

```
src/regimescan/
    data.py           # yfinance download + parquet caching
    scan.py           # rolling variance-ratio scan statistic
    significance.py   # block bootstrap null, local vs global p-values
tests/                # statistic sanity + false-positive calibration
notebooks/            # EDA and scan results
```

## Quickstart

```bash
pip install -r requirements.txt
python -m regimescan.data          # download & cache (no API key needed)
pytest
```

## Author

**Diallo Boye** — PhD in particle physics (CERN/ATLAS), Goldhaber Distinguished
Fellow at Brookhaven National Laboratory. Bump hunts are my day job:
[dialloboye.github.io](https://dialloboye.github.io)
