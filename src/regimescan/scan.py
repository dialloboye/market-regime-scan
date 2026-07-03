"""The scan statistic: a sliding variance-ratio test.

At each date t, compare the variance of returns in the window just before t
against the window just after t. Under the no-change null the log variance
ratio is near zero; a regime change shows up as a localized excursion —
the time-axis analogue of a bump over a smooth background.

We use the log of the variance ratio, symmetrized and standardized:

    T(t) = | ln( s2_after / s2_before ) | / se

with se the asymptotic standard error of a log variance ratio for iid data,
sqrt(2/n_before + 2/n_after). Returns are neither iid nor Gaussian, so the
asymptotic calibration is only a reference — honest p-values come from the
bootstrap in significance.py. This mirrors physics practice: the analytic
formula gives you the scan; toys give you the significance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def scan_statistic(returns: pd.Series, window: int = 60) -> pd.Series:
    """Standardized |log variance ratio| between adjacent windows.

    Value at date t uses returns (t-window, t] vs (t, t+window].
    Ends of the series (insufficient history/future) are NaN.
    """
    r = returns.dropna()
    var = r.pow(2).rolling(window).mean()          # centered-at-zero variance proxy
    s2_before = var                                 # window ending at t
    s2_after = var.shift(-window)                   # window ending at t+window
    se = np.sqrt(2.0 / window + 2.0 / window)
    stat = (np.log(s2_after / s2_before)).abs() / se
    return stat.reindex(returns.index)


def local_pvalues(stat: pd.Series) -> pd.Series:
    """Naive per-date p-value treating T(t) ~ |N(0,1)| (two-sided).

    This is what an analysis WITHOUT multiple-testing correction reports.
    Deliberately kept: the whole point is to contrast it with the global
    calibration in significance.py.
    """
    from scipy.stats import norm
    return pd.Series(2 * (1 - norm.cdf(stat)), index=stat.index)


def find_peaks(stat: pd.Series, threshold: float, min_separation: int = 120) -> pd.DataFrame:
    """Local maxima of the scan statistic above `threshold`, greedily
    deduplicated so that no two peaks are within `min_separation` trading
    days (a broad regime change otherwise yields dozens of 'discoveries').
    """
    s = stat.dropna()
    pos = {t: i for i, t in enumerate(s.index)}   # separation in samples, index-agnostic
    above = s[s > threshold].sort_values(ascending=False)
    peaks: list = []
    for t in above.index:
        if all(abs(pos[t] - pos[p]) > min_separation for p in peaks):
            peaks.append(t)
    out = pd.DataFrame({"date": peaks, "stat": [s[t] for t in peaks]})
    return out.sort_values("date").reset_index(drop=True)
