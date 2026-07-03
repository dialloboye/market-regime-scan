"""Tests guarding the two failure modes of a scan analysis:
missing a real break (power) and crying wolf on noise (calibration)."""
import numpy as np
import pandas as pd
import pytest

from regimescan.scan import scan_statistic, find_peaks
from regimescan.significance import (stationary_bootstrap,
                                     null_max_distribution, global_pvalue)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _series(x):
    return pd.Series(x, index=pd.RangeIndex(len(x)))


def test_no_break_means_small_statistic(rng):
    """On iid noise the scan should stay modest everywhere."""
    r = _series(rng.normal(0, 0.01, 3000))
    stat = scan_statistic(r, window=60)
    assert stat.max() < 6  # generous; typical max ~3 under null


def test_injected_break_is_detected(rng):
    """Volatility doubling at t=1500 must produce a clear peak near it."""
    r = np.concatenate([rng.normal(0, 0.01, 1500), rng.normal(0, 0.02, 1500)])
    stat = scan_statistic(_series(r), window=60)
    peak_loc = stat.idxmax()
    assert stat.max() > 4.5
    assert abs(peak_loc - 1500) < 90  # within ~1.5 windows of the truth


def test_peak_deduplication(rng):
    """One broad break must not be reported as many discoveries."""
    r = np.concatenate([rng.normal(0, 0.01, 1500), rng.normal(0, 0.03, 1500)])
    stat = scan_statistic(_series(r), window=60)
    peaks = find_peaks(stat, threshold=4, min_separation=120)
    assert len(peaks) <= 2


def test_bootstrap_preserves_length_and_values(rng):
    x = rng.normal(0, 1, 500)
    b = stationary_bootstrap(x, rng, mean_block=20)
    assert len(b) == len(x)
    assert set(np.round(b, 12)).issubset(set(np.round(x, 12)))


def test_global_pvalue_calibration(rng):
    """A null series must NOT be globally significant: its own max should sit
    comfortably inside the null-max distribution (this is the look-elsewhere
    point: local 3-sigma-ish maxima are normal)."""
    r = _series(rng.standard_t(df=5, size=2000) * 0.01)  # fat tails on purpose
    observed = scan_statistic(r, window=60).max()
    null_max = null_max_distribution(r, window=60, n_toys=60, seed=1)
    p = global_pvalue(observed, null_max)
    assert p > 0.05  # a pure-noise series must not be a discovery


def test_local_exceedances_are_common_under_null(rng):
    """The thesis of the project, as a test: noise regularly exceeds the
    naive local 3-sigma threshold somewhere in a long scan."""
    exceed = 0
    for seed in range(10):
        g = np.random.default_rng(seed)
        r = _series(g.normal(0, 0.01, 4000))
        if scan_statistic(r, window=60).max() > 3.0:
            exceed += 1
    assert exceed >= 5  # in at least half the toys
