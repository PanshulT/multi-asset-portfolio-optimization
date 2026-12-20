"""Multi-asset portfolio optimisation with Modern Portfolio Theory."""

from portfolio.data import ASSET_CLASSES, load_prices
from portfolio.stats import compute_returns, annualise
from portfolio.optimize import (
    PortfolioResult,
    efficient_frontier,
    max_sharpe,
    min_variance,
    portfolio_performance,
    random_portfolios,
)
from portfolio.recommend import recommend

__all__ = [
    "ASSET_CLASSES", "load_prices", "compute_returns", "annualise",
    "PortfolioResult", "efficient_frontier", "max_sharpe", "min_variance",
    "portfolio_performance", "random_portfolios", "recommend",
]
