"""Price loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ASSET_CLASSES = {
    "AMZN": "US equity",
    "JPM": "US equity",
    "JNJ": "US equity",
    "ULTRACEMCO.NS": "Indian equity",
    "DRREDDY.NS": "Indian equity",
    "PL=F": "Commodity (platinum)",
    "CL=F": "Energy (WTI crude)",
    "XRP-USD": "Crypto",
}


def load_prices(path: str | Path) -> pd.DataFrame:
    """Load a wide CSV of daily closes: a `Date` column plus one column per ticker."""
    prices = pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()
    if prices.empty or prices.shape[1] < 2:
        raise ValueError(f"{path}: expected a Date column and at least two asset columns")
    return prices.astype(float)
