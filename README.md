# Multi-Asset Portfolio Optimisation

[![tests](https://github.com/PanshulT/multi-asset-portfolio-optimization/actions/workflows/tests.yml/badge.svg)](https://github.com/PanshulT/multi-asset-portfolio-optimization/actions/workflows/tests.yml)

A **Modern Portfolio Theory** analysis of an eight-asset portfolio spanning **US and Indian equities, a precious-metal commodity, crude oil and a crypto-asset**. It covers FY 2024–25 (1 Apr 2024 – 30 Mar 2025).

The analysis was originally built in Excel. This repository re-implements it in Python, **reproduces the spreadsheet's results exactly** (pinned by tests), and then examines how sensitive those results are to how returns are aligned across markets.

![Efficient frontier with 20,000 random long-only portfolios, the capital market line, and the min-variance and max-Sharpe portfolios](reports/figures/efficient_frontier.png)

## The portfolio

| Ticker | Asset | Class |
|---|---|---|
| AMZN | Amazon | US equity |
| JPM | JPMorgan Chase | US equity |
| JNJ | Johnson & Johnson | US equity |
| ULTRACEMCO.NS | UltraTech Cement | Indian equity |
| DRREDDY.NS | Dr. Reddy's Laboratories | Indian equity |
| PL=F | Platinum futures | Commodity |
| CL=F | WTI crude oil futures | Energy |
| XRP-USD | XRP | Crypto |

## Method

1. **Returns**: daily simple returns, annualised mean (×252) and covariance (×252).
2. **Minimum-variance portfolio (MVP)**: minimises wᵀΣw subject to Σw = 1 and w ≥ 0 (long-only).
3. **Tangency portfolio**: maximises the Sharpe ratio (wᵀμ − r_f) / √(wᵀΣw) with r_f = 6.7%. A multi-start SLSQP search avoids the flat regions of the long-only Sharpe surface.
4. **Efficient frontier**: minimum variance for each target return from the MVP up to the best single asset, plotted against 20,000 random Dirichlet-weighted portfolios and the capital market line.
5. **Buy / hold / sell**: a transparent rule based on each asset's weight in the two optimal portfolios, relative to equal weight (see [`portfolio/recommend.py`](portfolio/recommend.py)):
   - **BUY**: the max-Sharpe portfolio holds at least 1/n of it.
   - **HOLD**: the max-Sharpe portfolio holds some of it, or it is a large minimum-variance diversifier.
   - **SELL**: neither optimal portfolio wants it.

## Results (reproducing the original analysis)

| Portfolio | Expected return | Volatility | Sharpe |
|---|---:|---:|---:|
| Minimum variance | 1.5% | 8.5% | −0.61 |
| **Maximum Sharpe** | **45.2%** | **20.3%** | **1.90** |

| Asset | Exp. return | Volatility | Avg. corr | Max-Sharpe wt | Min-var wt | Signal |
|---|---:|---:|---:|---:|---:|:---:|
| AMZN | 25.2% | 29.5% | 0.09 | 0.4% | 10.4% | SELL |
| JPM | 36.1% | 26.0% | 0.12 | 32.8% | 2.8% | **BUY** |
| JNJ | −3.8% | 16.0% | −0.09 | 0.0% | 40.2% | HOLD |
| UltraTech | 26.4% | 24.2% | 0.07 | 30.3% | 7.6% | **BUY** |
| Dr Reddy's | 0.7% | 21.5% | 0.00 | 0.0% | 17.5% | HOLD |
| Platinum | 18.5% | 24.5% | 0.05 | 15.8% | 8.7% | **BUY** |
| WTI crude | −36.4% | 25.3% | 0.06 | 0.0% | 12.6% | HOLD |
| XRP | 108.0% | 66.8% | 0.08 | 20.7% | 0.2% | **BUY** |

<p align="center">
  <img src="reports/figures/weights.png" width="49%" alt="Optimal portfolio weights">
  <img src="reports/figures/correlation.png" width="42%" alt="Correlation matrix of daily returns">
</p>

**Takeaways**
- Average pairwise correlation is close to zero (−0.09 to 0.12). The assets come from different markets and asset classes, which is why the MVP reaches 8.5% volatility while every single asset sits above 16%.
- The **minimum-variance portfolio is built around JNJ (40%)**, a defensive, negatively correlated holding. The **max-Sharpe portfolio** instead combines JPM, UltraTech, XRP and platinum.
- XRP has the highest return but 67% volatility. Its low correlation is what earns it a capped ~21% weight in the tangency portfolio, rather than its return alone.

## Robustness: how returns are aligned matters

The spreadsheet computed each day's return only when *every* asset had a price on that day **and** the day before. Crypto trades 7 days a week, while US and Indian exchanges keep different holidays, so this rule silently drops every return that spans a gap. Only **172** observations survive.

`--method aligned` first keeps only the dates on which all markets traded, then computes returns between consecutive common dates. This keeps **237** observations and loses no price moves:

| | Excel method (172 obs) | Aligned (237 obs) |
|---|---:|---:|
| Max-Sharpe return / vol | 45.2% / 20.3% | 90.8% / 48.1% |
| Max-Sharpe ratio | 1.90 | 1.75 |
| Max-Sharpe weights | JPM 33%, UltraTech 30%, XRP 21%, Platinum 16% | JPM 46%, XRP 41%, UltraTech 14% |
| Platinum signal | BUY | **SELL** |

The headline conclusion (overweight JPM, UltraTech and XRP) holds up. The platinum allocation does not: it depends on the data-handling choice. Mean-variance weights are very sensitive to estimation error, and one year of daily data is a short sample.

**Other limitations**: returns are in each asset's local currency (INR for the `.NS` stocks, USD for the rest) with no FX adjustment; one 6.7% risk-free rate is used for all of them; expected returns are historical means, which predict future returns poorly.

## Run it

```bash
pip install -r requirements.txt
python run_analysis.py                    # reproduce the original analysis → reports/
python run_analysis.py --method aligned   # robustness variant
pytest -q                                 # 8 tests, incl. exact match to the Excel results

# any other assets
pip install yfinance
python scripts/download_prices.py AAPL TCS.NS GC=F BTC-USD --start 2024-04-01 --end 2025-03-31 -o data/my.csv
python run_analysis.py --prices data/my.csv --rf 0.045
```

```
portfolio/
├── data.py        price loading, asset classes
├── stats.py       return alignment methods, annualisation
├── optimize.py    min-variance, max-Sharpe, efficient frontier, Monte Carlo
├── recommend.py   buy / hold / sell rule
└── plots.py       frontier, weights, correlation figures
run_analysis.py    CLI → reports/report*.md, summary*.json, figures/
```

Price data: Yahoo Finance daily closes.
