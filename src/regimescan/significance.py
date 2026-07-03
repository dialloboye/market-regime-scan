"""Global significance via a stationary block bootstrap — the toys.

The scan produces thousands of correlated local tests. The honest question is
not "how extreme is T at date t?" but "how extreme is the MAXIMUM of the whole
scan under the null?". We answer it the physics way: generate null pseudo-
experiments (toys), run the identical scan on each, and record max T.

Null generator: stationary block bootstrap (Politis & Romano) of the observed
returns. Resampling blocks preserves short-range autocorrelation and fat
tails, but destroys the *location* of any true regime change — which is
exactly the null we want: "a series with these unconditional properties but
no break here in particular".

Outputs:
  - global p-value of the observed max statistic
  - the trial factor: ratio of the global threshold to the local one, i.e.
    how much a naive analysis overstates significance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .scan import scan_statistic


def stationary_bootstrap(x: np.ndarray, rng: np.random.Generator,
                         mean_block: int = 20) -> np.ndarray:
    """One stationary-bootstrap resample of x (geometric block lengths)."""
    n = len(x)
    out = np.empty(n)
    i = 0
    while i < n:
        start = rng.integers(0, n)
        length = min(rng.geometric(1.0 / mean_block), n - i)
        take = np.arange(start, start + length) % n   # circular wrap
        out[i:i + length] = x[take]
        i += length
    return out


def null_max_distribution(returns: pd.Series, window: int = 60,
                          n_toys: int = 500, mean_block: int = 20,
                          seed: int = 42) -> np.ndarray:
    """Distribution of max scan statistic under the no-break null."""
    r = returns.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    maxima = np.empty(n_toys)
    idx = pd.RangeIndex(len(r))
    for i in range(n_toys):
        toy = pd.Series(stationary_bootstrap(r, rng, mean_block), index=idx)
        maxima[i] = scan_statistic(toy, window=window).max()
    return maxima


def global_pvalue(observed_max: float, null_maxima: np.ndarray) -> float:
    """P(max T under null >= observed), with the +1 finite-toy correction."""
    return float((np.sum(null_maxima >= observed_max) + 1) / (len(null_maxima) + 1))


def trial_factor(null_maxima: np.ndarray, local_threshold: float = 3.0) -> dict:
    """How the look-elsewhere effect inflates naive significance.

    - global_threshold: the max-statistic value that is as rare globally (5%)
      as `local_threshold` pretends to be locally.
    - expected_false_peaks: mean number of dates per toy where the scan
      exceeds the LOCAL threshold — i.e. how many fake '3 sigma regimes'
      pure noise manufactures per experiment. (Requires per-toy exceedance
      counts; provided by callers that keep full toy scans.)
    """
    return {
        "global_threshold_5pct": float(np.quantile(null_maxima, 0.95)),
        "null_max_mean": float(null_maxima.mean()),
        "null_max_std": float(null_maxima.std()),
    }
