"""Transparent buy / hold / sell signals from the optimised portfolios.

Rule of thumb, relative to an equal-weight (1/n) starting allocation:
  BUY   the tangency (max-Sharpe) portfolio holds at least 1/n of the asset
  HOLD  the tangency portfolio holds some of it, or the minimum-variance portfolio
        holds at least 1/n of it (a diversifier worth keeping for risk control)
  SELL  neither optimal portfolio wants a meaningful position
"""

from __future__ import annotations

import pandas as pd

from portfolio.optimize import PortfolioResult

MEANINGFUL = 0.01  # 1% weight


def recommend(
    mu: pd.Series,
    cov: pd.DataFrame,
    returns: pd.DataFrame,
    tangency: PortfolioResult,
    mvp: PortfolioResult,
    rf: float,
) -> pd.DataFrame:
    n = len(mu)
    equal = 1.0 / n
    vol = pd.Series(cov.values.diagonal() ** 0.5, index=mu.index)
    corr = returns.corr()
    avg_corr = (corr.sum() - 1.0) / (n - 1)

    rows = []
    for asset in mu.index:
        wt, wm = float(tangency.weights[asset]), float(mvp.weights[asset])
        if wt >= equal:
            signal, reason = "BUY", "large weight in the max-Sharpe portfolio"
        elif wt >= MEANINGFUL:
            signal, reason = "HOLD", "smaller position in the max-Sharpe portfolio"
        elif wm >= equal:
            signal, reason = "HOLD", "diversifier: large weight in the minimum-variance portfolio"
        else:
            signal, reason = "SELL", "not held by either optimal portfolio"
        rows.append({
            "asset": asset,
            "exp_return": mu[asset],
            "volatility": vol[asset],
            "sharpe": (mu[asset] - rf) / vol[asset],
            "avg_correlation": avg_corr[asset],
            "w_tangency": wt,
            "w_min_variance": wm,
            "signal": signal,
            "reason": reason,
        })
    return pd.DataFrame(rows).set_index("asset")
