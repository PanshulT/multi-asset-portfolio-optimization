"""Run the full portfolio analysis and write figures + a markdown report.

    python run_analysis.py                       # reproduce the original spreadsheet
    python run_analysis.py --method aligned      # improved return alignment
    python run_analysis.py --prices my.csv --rf 0.045
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from portfolio import (
    ASSET_CLASSES, annualise, compute_returns, efficient_frontier, load_prices,
    max_sharpe, min_variance, random_portfolios, recommend,
)
from portfolio.plots import correlation_plot, frontier_plot, weights_plot

ROOT = Path(__file__).resolve().parent


def run(prices_path: Path, rf: float, method: str, out_dir: Path) -> dict:
    prices = load_prices(prices_path)
    returns = compute_returns(prices, method)
    mu, cov = annualise(returns)

    mvp = min_variance(mu, cov, rf)
    tangency = max_sharpe(mu, cov, rf)
    frontier = efficient_frontier(mu, cov, rf)
    cloud = random_portfolios(mu, cov, rf)
    signals = recommend(mu, cov, returns, tangency, mvp, rf)

    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    suffix = "" if method == "excel" else f"_{method}"
    frontier_plot(mu, cov, rf, frontier, cloud, mvp, tangency, figures / f"efficient_frontier{suffix}.png")
    weights_plot(mvp, tangency, figures / f"weights{suffix}.png")
    correlation_plot(returns, figures / f"correlation{suffix}.png")

    summary = {
        "prices": prices_path.name,
        "period": [str(prices.index.min().date()), str(prices.index.max().date())],
        "method": method,
        "observations": len(returns),
        "risk_free_rate": rf,
        "min_variance": mvp.as_dict(),
        "max_sharpe": tangency.as_dict(),
        "equal_weight_sharpe": float((mu.mean() - rf) / (cov.values.mean() ** 0.5)),
    }
    (out_dir / f"summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    (out_dir / f"report{suffix}.md").write_text(_markdown(summary, signals))
    return summary


def _pct(x: float) -> str:
    return f"{x:.1%}"


def _markdown(summary: dict, signals) -> str:
    mvp, tan = summary["min_variance"], summary["max_sharpe"]
    lines = [
        f"# Portfolio report ({summary['method']} returns)",
        "",
        f"Period {summary['period'][0]} → {summary['period'][1]} · {summary['observations']} daily return "
        f"observations · risk-free rate {_pct(summary['risk_free_rate'])}",
        "",
        "| Portfolio | Expected return | Volatility | Sharpe |",
        "|---|---:|---:|---:|",
        f"| Minimum variance | {_pct(mvp['return'])} | {_pct(mvp['volatility'])} | {mvp['sharpe']:.2f} |",
        f"| Maximum Sharpe (tangency) | {_pct(tan['return'])} | {_pct(tan['volatility'])} | {tan['sharpe']:.2f} |",
        "",
        "| Asset | Class | Exp. return | Volatility | Sharpe | Avg. corr | Max-Sharpe wt | Min-var wt | Signal |",
        "|---|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for asset, row in signals.iterrows():
        lines.append(
            f"| {asset} | {ASSET_CLASSES.get(asset, '')} | {_pct(row.exp_return)} | {_pct(row.volatility)} | "
            f"{row.sharpe:.2f} | {row.avg_correlation:.2f} | {_pct(row.w_tangency)} | "
            f"{_pct(row.w_min_variance)} | **{row.signal}** |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prices", type=Path, default=ROOT / "data" / "prices_fy2024_25.csv")
    parser.add_argument("--rf", type=float, default=0.067, help="annual risk-free rate (default 6.7%%)")
    parser.add_argument("--method", choices=["excel", "aligned"], default="excel")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    summary = run(args.prices, args.rf, args.method, args.out)
    print(json.dumps({k: summary[k] for k in ("method", "observations")}, indent=2))
    for name in ("min_variance", "max_sharpe"):
        p = summary[name]
        print(f"{name:13s} return {p['return']:.4f}  vol {p['volatility']:.4f}  sharpe {p['sharpe']:.4f}")


if __name__ == "__main__":
    main()
