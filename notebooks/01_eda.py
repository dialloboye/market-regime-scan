"""EDA — the stylized facts, then the first look at the scan statistic.

Run:  python notebooks/01_eda.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from regimescan.data import log_returns
from regimescan.scan import scan_statistic, find_peaks

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

prices = pd.read_parquet(ROOT / "data" / "prices.parquet")
r = log_returns(prices)
spx = r["spx"].dropna()

EVENTS = {
    "GFC (Lehman)": "2008-09-15",
    "Flash crash": "2010-05-06",
    "Vol-mageddon": "2018-02-05",
    "COVID": "2020-02-24",
    "2022 rate shock": "2022-01-03",
}

# ---------------------------------------------------------------- fig 1: price history + events
fig, ax = plt.subplots(figsize=(12, 4))
prices["spx"].plot(ax=ax, color="#33658D", lw=0.9, logy=True)
for label, d in EVENTS.items():
    ax.axvline(pd.Timestamp(d), color="#C13527", lw=0.7, ls="--", alpha=0.7)
ax.set_title("S&P 500, 2000-2026 (log scale) — dashed lines: known stress events")
ax.set_ylabel("index level"); ax.set_xlabel("")
fig.tight_layout(); fig.savefig(FIG / "01_price_history.png", dpi=150)

# ---------------------------------------------------------------- fig 2: volatility clustering
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(spx.index, spx * 100, lw=0.4, color="#33658D")
ax.set_title("Daily S&P 500 log-returns — volatility clusters, it does not arrive uniformly")
ax.set_ylabel("%"); ax.set_xlabel("")
fig.tight_layout(); fig.savefig(FIG / "02_returns.png", dpi=150)

# ---------------------------------------------------------------- fig 3: fat tails
fig, ax = plt.subplots(figsize=(8, 4.5))
z = (spx - spx.mean()) / spx.std()
ax.hist(z, bins=200, density=True, color="#A8C3D9", label="observed (standardized)")
xs = np.linspace(-8, 8, 400)
ax.plot(xs, stats.norm.pdf(xs), color="#C13527", lw=1.4, label="Gaussian")
ax.set_yscale("log"); ax.set_xlim(-8, 8); ax.set_ylim(1e-5, 1)
ax.set_title("Return distribution vs Gaussian (log scale) — the tails are the story")
ax.legend()
fig.tight_layout(); fig.savefig(FIG / "03_fat_tails.png", dpi=150)

kurt = float(stats.kurtosis(spx))
beyond3 = float((np.abs(z) > 3).mean())
print(f"[eda] excess kurtosis (SPX): {kurt:.1f}  (Gaussian: 0)")
print(f"[eda] |z|>3 days: {beyond3:.3%} observed vs {2*(1-stats.norm.cdf(3)):.3%} Gaussian")

# ---------------------------------------------------------------- fig 4: rolling volatility
fig, ax = plt.subplots(figsize=(12, 3.5))
vol = spx.rolling(60).std() * np.sqrt(252) * 100
ax.plot(vol.index, vol, lw=0.8, color="#33658D")
ax.set_title("60-day rolling volatility, annualized — regimes are visible to the naked eye")
ax.set_ylabel("%"); ax.set_xlabel("")
fig.tight_layout(); fig.savefig(FIG / "04_rolling_vol.png", dpi=150)

# ---------------------------------------------------------------- fig 5: THE scan
stat = scan_statistic(spx, window=60)
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(stat.index, stat, lw=0.6, color="#33658D")
ax.axhline(3, color="#C13527", lw=1, ls="--", label='naive local "3 sigma"')
for label, d in EVENTS.items():
    t = pd.Timestamp(d)
    ax.axvline(t, color="#16222C", lw=0.5, ls=":", alpha=0.5)
    ax.annotate(label, (t, 6.8), fontsize=7.5, color="#16222C",
                ha="left", va="top", rotation=90)
ax.set_title("Variance-ratio scan statistic, S&P 500 — how many of these excursions are real?")
ax.set_ylabel("standardized |log var ratio|"); ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "05_scan_spx.png", dpi=150)

peaks = find_peaks(stat, threshold=3.0, min_separation=120)
print(f"[eda] scan max: {stat.max():.1f} on {stat.idxmax():%Y-%m-%d}")
print(f"[eda] local-3sigma peaks (deduplicated, SPX alone): {len(peaks)}")
print(peaks.to_string(index=False))
print(f"[eda] 5 figures saved to {FIG}")
