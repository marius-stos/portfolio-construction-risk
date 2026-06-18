"""Matplotlib helpers for backtest and risk visualization."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .risk import drawdown_series

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def plot_equity(results: dict, logy: bool = True, path: str | None = None):
    fig, ax = plt.subplots(figsize=(11, 6))
    for name, res in results.items():
        eq = res.equity if hasattr(res, "equity") else (1 + res).cumprod()
        ax.plot(eq.index, eq.values, label=name, lw=1.4)
    if logy:
        ax.set_yscale("log")
    ax.set_title("Cumulative growth of $1 (net of costs)")
    ax.set_ylabel("Equity (log scale)" if logy else "Equity")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def plot_drawdown(results: dict, path: str | None = None):
    fig, ax = plt.subplots(figsize=(11, 4))
    for name, res in results.items():
        r = res.returns if hasattr(res, "returns") else res
        dd = drawdown_series(r)
        ax.plot(dd.index, dd.values * 100, label=name, lw=1.1)
    ax.set_title("Drawdown")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def plot_weights(weights: pd.DataFrame, title: str = "Weights over time", path: str | None = None):
    fig, ax = plt.subplots(figsize=(11, 5))
    w = weights.clip(lower=0)
    ax.stackplot(w.index, w.T.values, labels=list(w.columns))
    ax.set_title(title)
    ax.set_ylabel("Weight")
    ax.set_ylim(0, 1)
    ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def plot_risk_contributions(rc: pd.DataFrame, title: str = "Risk contributions", path: str | None = None):
    fig, ax = plt.subplots(figsize=(10, 5))
    rc = rc.sort_values("pct_rc", ascending=True)
    ax.barh(rc.index, rc["pct_rc"].values * 100, color="#4c72b0")
    ax.set_title(title)
    ax.set_xlabel("Share of portfolio risk (%)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig
