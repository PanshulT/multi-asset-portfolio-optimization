"""Tests. The expected numbers are the outputs of the original Excel analysis
(portfolio_analysis_complete.xlsx), which this package must reproduce."""

from pathlib import Path

import numpy as np
import pytest

from portfolio import (
    annualise, compute_returns, efficient_frontier, load_prices, max_sharpe,
    min_variance, random_portfolios, recommend,
)

PRICES = Path(__file__).resolve().parents[1] / "data" / "prices_fy2024_25.csv"
RF = 0.067


@pytest.fixture(scope="module")
def inputs():
    prices = load_prices(PRICES)
    returns = compute_returns(prices, "excel")
    mu, cov = annualise(returns)
    return prices, returns, mu, cov


def test_returns_match_spreadsheet_conventions(inputs):
    prices, returns, mu, _ = inputs
    assert list(prices.columns) == ["AMZN", "JPM", "JNJ", "ULTRACEMCO.NS", "DRREDDY.NS", "PL=F", "CL=F", "XRP-USD"]
    assert len(returns) == 172
    assert mu["AMZN"] == pytest.approx(0.2516295016, abs=1e-9)
    assert mu["CL=F"] == pytest.approx(-0.3644545025, abs=1e-9)


def test_min_variance_reproduces_excel(inputs):
    _, _, mu, cov = inputs
    mvp = min_variance(mu, cov, RF)
    assert mvp.expected_return == pytest.approx(0.0151779, abs=1e-5)
    assert mvp.volatility == pytest.approx(0.0851058, abs=1e-5)
    assert mvp.sharpe == pytest.approx(-0.608914, abs=1e-3)
    assert mvp.weights["JNJ"] == pytest.approx(0.4020, abs=2e-3)


def test_max_sharpe_reproduces_excel(inputs):
    _, _, mu, cov = inputs
    tan = max_sharpe(mu, cov, RF)
    assert tan.sharpe == pytest.approx(1.897033, abs=1e-4)
    assert tan.expected_return == pytest.approx(0.452231, abs=1e-3)
    expected = {"JPM": 0.32799, "ULTRACEMCO.NS": 0.30296, "PL=F": 0.15821, "XRP-USD": 0.2070}
    for asset, weight in expected.items():
        assert tan.weights[asset] == pytest.approx(weight, abs=3e-3)


@pytest.mark.parametrize("method", ["excel", "aligned"])
def test_weights_are_long_only_and_fully_invested(method):
    returns = compute_returns(load_prices(PRICES), method)
    mu, cov = annualise(returns)
    for result in (min_variance(mu, cov, RF), max_sharpe(mu, cov, RF)):
        assert result.weights.min() >= 0
        assert result.weights.sum() == pytest.approx(1.0)


def test_aligned_method_keeps_more_observations():
    prices = load_prices(PRICES)
    assert len(compute_returns(prices, "aligned")) > len(compute_returns(prices, "excel"))


def test_frontier_is_efficient_and_dominates_random_portfolios(inputs):
    _, _, mu, cov = inputs
    frontier = efficient_frontier(mu, cov, RF, points=25)
    assert np.all(np.diff(frontier["return"]) >= -1e-9)
    assert np.all(np.diff(frontier["volatility"]) >= -1e-6)
    tan = max_sharpe(mu, cov, RF)
    cloud = random_portfolios(mu, cov, RF, n=5000)
    assert cloud["sharpe"].max() <= tan.sharpe + 1e-9


def test_recommendations(inputs):
    _, returns, mu, cov = inputs
    tan, mvp = max_sharpe(mu, cov, RF), min_variance(mu, cov, RF)
    signals = recommend(mu, cov, returns, tan, mvp, RF)["signal"]
    assert signals["JPM"] == "BUY"
    assert signals["JNJ"] == "HOLD"      # diversifier: 40% of the min-variance portfolio
    assert signals["AMZN"] == "SELL"
    assert set(signals) <= {"BUY", "HOLD", "SELL"}
