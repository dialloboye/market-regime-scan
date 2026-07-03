"""Market data ingestion via yfinance, with local parquet caching.

Usage:
    python -m regimescan.data              # default universe, 2000 -> today
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# Kept deliberately small and liquid: index, sectors, duration, gold.
UNIVERSE = {
    "^GSPC": "spx",
    "XLK": "tech", "XLF": "financials", "XLE": "energy", "XLV": "health",
    "XLI": "industrials", "XLP": "staples", "XLY": "discretionary",
    "XLU": "utilities", "XLB": "materials",
    "TLT": "bonds_20y", "GLD": "gold",
}
START = "2000-01-01"


def download(start: str = START) -> pd.DataFrame:
    """Adjusted close prices, columns renamed to friendly labels."""
    import yfinance as yf  # local import: tests must not require network

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = DATA_DIR / "prices.parquet"
    if cache.exists():
        print(f"[data] cache hit: {cache}")
        return pd.read_parquet(cache)

    print(f"[data] downloading {len(UNIVERSE)} tickers from Yahoo Finance...")
    raw = yf.download(list(UNIVERSE), start=start, auto_adjust=True, progress=False)
    prices = raw["Close"].rename(columns=UNIVERSE).sort_index()
    prices.to_parquet(cache)
    print(f"[data] saved {prices.shape[0]} rows x {prices.shape[1]} cols -> {cache}")
    return prices


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log-returns; drops the leading NaN row.

    Note GLD starts in 2004 and TLT in 2002: columns have different histories.
    The scan handles each column independently, so we keep NaNs rather than
    truncating the panel to the shortest series.
    """
    return np.log(prices / prices.shift(1)).iloc[1:]


if __name__ == "__main__":
    prices = download()
    r = log_returns(prices)
    print(r.describe().T[["count", "mean", "std", "min", "max"]])
