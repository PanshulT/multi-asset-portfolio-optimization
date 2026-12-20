"""Figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portfolio.optimize import PortfolioResult  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
})
BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#9ca3af"
SHORT_NAMES = {
    "ULTRACEMCO.NS": "UltraTech", "DRREDDY.NS": "Dr Reddy's",
    "PL=F": "Platinum", "CL=F": "WTI crude", "XRP-USD": "XRP",
}


def _label(asset: str) -> str:
    return SHORT_NAMES.get(asset, asset)


def frontier_plot(
    mu: pd.Series, cov: pd.DataFrame, rf: float,
    frontier: pd.DataFrame, cloud: pd.DataFrame,
    mvp: PortfolioResult, tangency: PortfolioResult, path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(cloud["volatility"], cloud["return"], c=cloud["sharpe"], cmap="viridis",
                    s=3, alpha=0.35, rasterized=True)
    fig.colorbar(sc, ax=ax, label="Sharpe ratio")
    ax.plot(frontier["volatility"], frontier["return"], color="black", lw=2, label="Efficient frontier")

    x = np.linspace(0, max(frontier["volatility"].max(), tangency.volatility) * 1.05, 50)
    ax.plot(x, rf + tangency.sharpe * x, ls="--", color=ORANGE, lw=1.3, label="Capital market line")

    vols = np.sqrt(np.diag(cov.values))
    ax.scatter(vols, mu.values, color=GREY, edgecolor="black", s=40, zorder=3)
    # Alternate label sides for points that sit close together.
    placed: list[tuple[float, float]] = []
    for name, v, r in zip(mu.index, vols, mu.values):
        crowded = any(abs(v - pv) < 0.07 and abs(r - pr) < 0.06 for pv, pr in placed)
        offset, ha = ((-6, -10), "right") if crowded else ((5, 3), "left")
        ax.annotate(_label(name), (v, r), xytext=offset, textcoords="offset points", fontsize=8, ha=ha)
        placed.append((v, r))

    ax.scatter(mvp.volatility, mvp.expected_return, marker="D", s=80, color=BLUE, zorder=4,
               label=f"Min variance (σ {mvp.volatility:.1%})")
    ax.scatter(tangency.volatility, tangency.expected_return, marker="*", s=220, color=ORANGE, zorder=4,
               label=f"Max Sharpe (SR {tangency.sharpe:.2f})")
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annualised expected return")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Efficient frontier: 8 assets, long-only")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def weights_plot(mvp: PortfolioResult, tangency: PortfolioResult, path: Path) -> None:
    df = pd.DataFrame({"Min variance": mvp.weights, "Max Sharpe": tangency.weights}).rename(index=_label)
    fig, ax = plt.subplots(figsize=(8, 4))
    df.plot.bar(ax=ax, color=[BLUE, ORANGE], width=0.75)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Weight")
    ax.set_title("Optimal portfolio weights")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def correlation_plot(returns: pd.DataFrame, path: Path) -> None:
    corr = returns.corr().rename(index=_label, columns=_label)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.iat[i, j]) > 0.6 else "black")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation of daily returns")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
