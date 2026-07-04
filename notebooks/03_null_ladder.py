"""The null ladder: the same scan judged against three definitions of noise.

    1. Gaussian i.i.d.   — textbook noise: matched variance, no fat tails
    2. Empirical i.i.d.  — shuffled real returns: fat tails, no clustering
    3. Block bootstrap   — fat tails AND short-range volatility clustering

The point: a peak's significance is a statement about the null, not just the
data. Identical physics lesson: a bump's significance depends on the
background model.

Run:  python notebooks/03_null_ladder.py     (~1 min)

Produces:
  - reports/figures/08_null_ladder.png       (the money figure)
  - reports/figures/09_block_sensitivity.png (robustness of the threshold)
  - markdown table for the README
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regimescan.data import log_returns
from regimescan.scan import scan_statistic, find_peaks
from regimescan.significance import stationary_bootstrap

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"

WINDOW, N_TOYS, LOCAL_T = 60, 500, 3.0

prices = pd.read_parquet(ROOT / "data" / "prices.parquet")
spx = log_returns(prices)["spx"].dropna()
r = spx.to_numpy()
n = len(r)
idx = pd.RangeIndex(n)

stat = scan_statistic(spx, window=WINDOW)
peaks = find_peaks(stat, threshold=LOCAL_T, min_separation=120)
print(f"[ladder] observed: {len(peaks)} local-3sigma peaks, max={stat.max():.1f}")

# ---------------------------------------------------------------- the three nulls
def toy_gaussian(rng):   return pd.Series(rng.normal(0, r.std(), n), index=idx)
def toy_shuffle(rng):    return pd.Series(rng.permutation(r), index=idx)
def toy_block(rng, b=20): return pd.Series(stationary_bootstrap(r, rng, b), index=idx)

NULLS = {
    "Gaussian i.i.d.":  toy_gaussian,
    "Empirical i.i.d. (shuffle)": toy_shuffle,
    "Block bootstrap (b=20)": toy_block,
}

def max_dist(toy_fn, n_toys=N_TOYS, seed=42):
    rng = np.random.default_rng(seed)
    return np.array([scan_statistic(toy_fn(rng), window=WINDOW).max()
                     for _ in range(n_toys)])

results = {}
for name, fn in NULLS.items():
    null_max = max_dist(fn)
    thresh = float(np.quantile(null_max, 0.95))
    surv = peaks[peaks["stat"] > thresh]
    results[name] = dict(null_max=null_max, thresh=thresh, survivors=surv)
    print(f"[ladder] {name}: threshold={thresh:.1f}, survivors={len(surv)}")

# ---------------------------------------------------------------- README table
print("\n--- paste into README ---")
print("| Null model | Global 5% threshold | Survivors (of "
      f"{len(peaks)} local peaks) |")
print("|---|---|---|")
for name, res in results.items():
    print(f"| {name} | {res['thresh']:.1f} | {len(res['survivors'])} |")
print("--- end ---\n")

# ---------------------------------------------------------------- fig 8: the ladder
colors = {"Gaussian i.i.d.": "#A8C3D9",
          "Empirical i.i.d. (shuffle)": "#33658D",
          "Block bootstrap (b=20)": "#16222C"}
fig, ax = plt.subplots(figsize=(11, 5))
for name, res in results.items():
    ax.hist(res["null_max"], bins=40, density=True, alpha=0.55,
            color=colors[name], label=f"{name}  (5%: {res['thresh']:.1f})")
    ax.axvline(res["thresh"], color=colors[name], lw=1.2, ls="--")
# observed peaks as rug marks
ax.plot(peaks["stat"], np.full(len(peaks), -0.008), "|", ms=14,
        color="#C13527", label=f"observed peaks (n={len(peaks)})")
ax.set_ylim(bottom=-0.02)
ax.set_xlabel("max scan statistic under the null")
ax.set_ylabel("density")
ax.set_title("Same peaks, three nulls — significance is a statement about what you call noise")
ax.legend()
fig.tight_layout(); fig.savefig(FIG / "08_null_ladder.png", dpi=150)

# ---------------------------------------------------------------- fig 9: block-length sensitivity
blocks = [5, 10, 20, 40, 60]
threshs = []
for b in blocks:
    nm = max_dist(lambda rng, b=b: toy_block(rng, b), n_toys=200, seed=7)
    threshs.append(float(np.quantile(nm, 0.95)))
    print(f"[ladder] block sensitivity: b={b} -> threshold {threshs[-1]:.1f}")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(blocks, threshs, "o-", color="#33658D")
ax.axhline(float(stat.max()), color="#C13527", lw=1.2, ls="--",
           label=f"observed max = {stat.max():.1f} (COVID)")
ax.set_xlabel("mean bootstrap block length (days)")
ax.set_ylabel("global 5% threshold")
ax.set_title("The verdict on COVID depends on how much clustering the null keeps")
ax.legend()
fig.tight_layout(); fig.savefig(FIG / "09_block_sensitivity.png", dpi=150)

print(f"[ladder] figures saved to {FIG}")
