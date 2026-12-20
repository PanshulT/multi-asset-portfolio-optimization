"""Return and risk estimation."""

from __future__ import annotations

from typing import Literal

import pandas as pd

TRADING_DAYS = 252
Method = Literal["excel", "aligned"]


def compute_returns(prices: pd.DataFrame, method: Method = "excel") -> pd.DataFrame:
    """Daily simple returns.

    excel    Reproduces the original spreadsheet: day-over-day change on the raw
             calendar, keeping only rows where *every* asset has a price today and
             yesterday. Because crypto trades daily while US/Indian markets keep
             different holidays, this discards every return that spans a gap.
    aligned  Keeps only dates on which every asset traded, then takes returns
             between consecutive common dates. No return is thrown away, so
             multi-day moves (e.g. over a holiday) are still counted.
    """
    if method == "excel":
        return prices.pct_change(fill_method=None).dropna(how="any")
    if method == "aligned":
        return prices.dropna(how="any").pct_change().dropna(how="any")
    raise ValueError(f"unknown method {method!r}")


def annualise(returns: pd.DataFrame, periods: int = TRADING_DAYS) -> tuple[pd.Series, pd.DataFrame]:
    """Annualised mean return vector and covariance matrix."""
    return returns.mean() * periods, returns.cov() * periods
