# Market Regime Scan — the look-elsewhere effect in finance

![CI](https://github.com/dialloboye/market-regime-scan/actions/workflows/ci.yml/badge.svg)
Detecting volatility regime changes in 26 years of multi-asset data — with the
multiple-testing honesty of a particle-physics bump hunt.



> **The premise.** Scan enough windows and you will always find a "significant"
> regime change, exactly as a mass-spectrum scan always contains a local 3σ bump.
> Physics solved this decades ago: report *global* significance, corrected for the
> trial factor (the look-elsewhere effect). Quantitative finance suffers the same
> disease under other names — backtest overfitting, p-hacked signals — and this
> project applies the physics discipline to market regime detection.

## Results (snapshot)

**Key findings**
- A naive scan of 26 years of S&P 500 returns finds **27 local "3σ" regime
  changes** — yet pure noise with the same fat tails and short-range
  clustering manufactures **34.9** of them per experiment. The real market
  produces *fewer* sharp contrasts than its own shuffled shadow: the
  signature of volatility clustering.
- Verdicts depend on the null: **18 of 27 peaks survive** against textbook
  Gaussian noise, **5** once fat tails are kept, **1** (COVID) once
  clustering is kept too.
- Even COVID's survival is conditional: for bootstrap blocks ≳ 30 days the
  null absorbs COVID-magnitude episodes as ordinary realizations of the
  volatility process. Significance is a statement about what you call noise.

*Scan: variance-ratio statistic, 60-day adjacent windows, deduplicated peaks;
global thresholds from 500 toys per null (`notebooks/02_significance.py`,
`notebooks/03_null_ladder.py`).*

| Null model | Global 5% threshold | Survivors (of 27 local peaks) |
|---|---|---|
| Gaussian i.i.d. | 4.3 | 18 |
| Empirical i.i.d. (shuffle) | 8.7 | 5 |
| Block bootstrap (b=20) | 16.3 | 1 — COVID (2020-01-23), global p = 0.036 |

![The null ladder](reports/figures/08_null_ladder.png)
![Block-length sensitivity](reports/figures/09_block_sensitivity.png)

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
5. **Null ladder** — the same peaks judged against three nulls of increasing
   realism (Gaussian i.i.d. → empirical shuffle → block bootstrap), with known
   events (GFC, Volmageddon, COVID) as reference points. The survivor list
   shrinks 18 → 5 → 1 as the null gets more honest.

## Limitations (read this first)

- Detection is retrospective, not predictive: a break is visible only once the
  "after" window has elapsed. This is a study of statistical honesty, not a
  trading signal.
- The variance-ratio statistic targets volatility regimes; mean-shift and
  correlation-regime breaks need different statistics (future work).
- Block bootstrap preserves short-range dependence but not long-memory effects;
  global p-values are approximate.

- The global threshold is sensitive to the bootstrap block length: long blocks
  let the null absorb genuine regime structure (signal contamination — the
  sidebands swallowing the peak). The choice of b is a statement about what
  counts as "the process" vs "an event"; we report the full sensitivity curve
  rather than a single verdict.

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
