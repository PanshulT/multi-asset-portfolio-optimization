"""Mean-variance optimisation (long-only, fully invested)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class PortfolioResult:
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe: float

    def as_dict(self) -> dict:
        return {
            "return": self.expected_return,
            "volatility": self.volatility,
            "sharpe": self.sharpe,
            "weights": self.weights.round(6).to_dict(),
        }


def portfolio_performance(weights, mu: pd.Series, cov: pd.DataFrame, rf: float) -> tuple[float, float, float]:
    w = np.asarray(weights, dtype=float)
    ret = float(w @ mu.values)
    vol = float(np.sqrt(w @ cov.values @ w))
    return ret, vol, (ret - rf) / vol if vol > 0 else float("nan")


def _solve(objective, n: int, extra_constraints=(), x0=None) -> np.ndarray:
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, *extra_constraints]
    result = minimize(
        objective,
        x0=np.full(n, 1.0 / n) if x0 is None else x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"optimisation failed: {result.message}")
    w = np.clip(result.x, 0.0, None)
    return w / w.sum()


def _result(w: np.ndarray, mu: pd.Series, cov: pd.DataFrame, rf: float) -> PortfolioResult:
    ret, vol, sharpe = portfolio_performance(w, mu, cov, rf)
    return PortfolioResult(pd.Series(w, index=mu.index), ret, vol, sharpe)


def min_variance(mu: pd.Series, cov: pd.DataFrame, rf: float) -> PortfolioResult:
    """Global minimum-variance portfolio (MVP)."""
    c = cov.values
    w = _solve(lambda w: w @ c @ w, len(mu))
    return _result(w, mu, cov, rf)


def max_sharpe(mu: pd.Series, cov: pd.DataFrame, rf: float) -> PortfolioResult:
    """Tangency portfolio: maximum Sharpe ratio for risk-free rate `rf`."""
    m, c = mu.values, cov.values

    def neg_sharpe(w):
        vol = np.sqrt(w @ c @ w)
        return -(w @ m - rf) / vol

    # Multi-start: the long-only Sharpe surface can have flat regions.
    n = len(mu)
    starts = [np.full(n, 1.0 / n)] + [np.eye(n)[i] * 0.5 + 0.5 / n for i in range(n)]
    best = min((_solve(neg_sharpe, n, x0=x0) for x0 in starts), key=neg_sharpe)
    return _result(best, mu, cov, rf)


def efficient_frontier(mu: pd.Series, cov: pd.DataFrame, rf: float, points: int = 60) -> pd.DataFrame:
    """Minimum volatility for each target return between the MVP and the best single asset.

    Uses a "return >= target" inequality, which is equivalent on the efficient
    branch and numerically more robust near the corner where the only feasible
    portfolio is 100% in the highest-return asset.
    """
    c = cov.values
    mvp = min_variance(mu, cov, rf)
    top = float(mu.max())
    targets = np.linspace(mvp.expected_return, top, points)
    rows, x0 = [], mvp.weights.values
    for target in targets:
        if target >= top - 1e-9:
            w = (mu.values == top).astype(float)  # corner: all-in on the best asset
        else:
            cons = ({"type": "ineq", "fun": lambda w, t=target: w @ mu.values - t},)
            try:
                w = _solve(lambda w: w @ c @ w, len(mu), cons, x0=x0)
            except RuntimeError:
                continue
        x0 = w
        ret, vol, sharpe = portfolio_performance(w, mu, cov, rf)
        rows.append({"return": ret, "volatility": vol, "sharpe": sharpe, **dict(zip(mu.index, w))})
    return pd.DataFrame(rows)


def random_portfolios(mu: pd.Series, cov: pd.DataFrame, rf: float, n: int = 20000, seed: int = 0) -> pd.DataFrame:
    """Monte Carlo long-only portfolios (Dirichlet weights) to visualise the feasible set."""
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(len(mu)), size=n)
    ret = w @ mu.values
    vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov.values, w))
    return pd.DataFrame({"return": ret, "volatility": vol, "sharpe": (ret - rf) / vol})
