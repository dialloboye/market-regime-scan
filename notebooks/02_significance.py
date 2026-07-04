"""The toys: global significance for the S&P 500 scan.

Run:  python notebooks/02_significance.py     (~2-5 min for 500 toys)

Produces:
  - reports/figures/06_null_max.png      (null max-statistic distribution)
  - reports/figures/07_scan_verdict.png  (scan with local AND global thresholds)
  - verdict table printed as markdown (paste into README)
"""
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regimescan.data import log_returns
from regimescan.scan import scan_statistic, find_peaks
from regimescan.significance import (stationary_bootstrap,
                                     global_pvalue)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"

WINDOW, N_TOYS, MEAN_BLOCK, LOCAL_T = 60, 500, 20, 3.0

prices = pd.read_parquet(ROOT / "data" / "prices.parquet")
spx = log_returns(prices)["spx"].dropna()

# ---------------------------------------------------------------- observed scan
stat = scan_statistic(spx, window=WINDOW)
peaks = find_peaks(stat, threshold=LOCAL_T, min_separation=120)
obs_max = float(stat.max())
print(f"[sig] observed: max={obs_max:.1f}, local-3sigma peaks={len(peaks)}")

# ---------------------------------------------------------------- toys
r = spx.to_numpy()
rng = np.random.default_rng(42)
idx = pd.RangeIndex(len(r))
null_max = np.empty(N_TOYS)
null_npeaks = np.empty(N_TOYS)
t0 = time.time()
for i in range(N_TOYS):
    toy = pd.Series(stationary_bootstrap(r, rng, MEAN_BLOCK), index=idx)
    toy_stat = scan_statistic(toy, window=WINDOW)
    null_max[i] = toy_stat.max()
    null_npeaks[i] = len(find_peaks(toy_stat, threshold=LOCAL_T, min_separation=120))
    if (i + 1) % 100 == 0:
        print(f"[sig] {i+1}/{N_TOYS} toys ({time.time()-t0:.0f}s)")

glob_thresh = float(np.quantile(null_max, 0.95))
p_global = global_pvalue(obs_max, null_max)
fake_peaks = float(null_npeaks.mean())

print(f"\n[sig] global 5% threshold (max over 26y scan): {glob_thresh:.1f}"
      f"   vs naive local 3.0")
print(f"[sig] expected fake local-3sigma peaks per 26y of pure noise: {fake_peaks:.1f}")
print(f"[sig] observed max {obs_max:.1f}: global p = {p_global:.4f}")

# ---------------------------------------------------------------- verdicts
survivors = peaks[peaks["stat"] > glob_thresh].copy()
print("\n--- paste into README ---")
print("| Question | Answer |")
print("|---|---|")
print(f"| Local \"3σ\" excesses found in the scan | {len(peaks)} |")
print(f"| Expected under pure noise (per 26-year scan) | {fake_peaks:.1f} |")
print(f"| Global 5% threshold implied by the toys | T > {glob_thresh:.1f} |")
print(f"| Breaks surviving at global significance | {len(survivors)} |")
print(f"| Survivor dates | {', '.join(d.strftime('%Y-%m-%d') for d in survivors['date'])} |")
print("--- end ---\n")

# ---------------------------------------------------------------- fig 6: null max distribution
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(null_max, bins=40, color="#A8C3D9", edgecolor="none",
        label=f"max of scan under null ({N_TOYS} toys)")
ax.axvline(LOCAL_T, color="#5C6C79", lw=1.2, ls=":",
           label='naive local "3σ" threshold')
ax.axvline(glob_thresh, color="#C13527", lw=1.4, ls="--",
           label=f"global 5% threshold = {glob_thresh:.1f}")
ax.axvline(obs_max, color="#16222C", lw=1.6,
           label=f"observed max = {obs_max:.1f}")
ax.set_xlabel("max scan statistic"); ax.set_ylabel("toys")
ax.set_title("The look-elsewhere effect, in one picture")
ax.legend()
fig.tight_layout(); fig.savefig(FIG / "06_null_max.png", dpi=150)

# ---------------------------------------------------------------- fig 7: scan with both thresholds
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(stat.index, stat, lw=0.6, color="#33658D")
ax.axhline(LOCAL_T, color="#5C6C79", lw=1, ls=":", label='naive local "3σ"')
ax.axhline(glob_thresh, color="#C13527", lw=1.2, ls="--",
           label=f"global 5% (toys): {glob_thresh:.1f}")
for _, row in survivors.iterrows():
    ax.annotate(row["date"].strftime("%Y-%m"), (row["date"], row["stat"] + 0.3),
                fontsize=7.5, ha="center", color="#16222C")
ax.set_title("Same scan, honest threshold — survivors annotated")
ax.set_ylabel("standardized |log var ratio|"); ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "07_scan_verdict.png", dpi=150)

print(f"[sig] figures saved to {FIG}")
