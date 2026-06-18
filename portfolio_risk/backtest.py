"""Walk-forward rebalancing backtest engine.

The engine is deliberately simple and honest:

- At each rebalance date it estimates the covariance (and, if needed, expected
  returns) from a *trailing* window only — no look-ahead.
- New weights are applied on the next period; between rebalances weights drift
  with realized returns.
- Transaction costs are charged on the turnover at each rebalance.

It returns a :class:`BacktestResult` bundling the net return series, the gross
series, the weight history, and the realized turnover.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import covariance as cov_mod
from . import optimizers as opt_mod

REBALANCE_RULES = {
    "D": 1,
    "W": 5,
    "M": 21,
    "Q": 63,
    "Y": 252,
}


@dataclass
class BacktestResult:
    returns: pd.Series          # net-of-cost portfolio returns
    gross_returns: pd.Series    # before transaction costs
    weights: pd.DataFrame       # weights applied, indexed by rebalance date
    turnover: pd.Series         # one-way turnover at each rebalance
    name: str = "strategy"

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns.fillna(0)).cumprod()

    @property
    def avg_turnover(self) -> float:
        return float(self.turnover.mean()) if len(self.turnover) else 0.0


def _expected_returns(window: pd.DataFrame, periods_per_year: int) -> pd.Series:
    """Trailing mean as a naive expected-return proxy (annualized)."""
    return window.mean() * periods_per_year


def run_backtest(
    returns: pd.DataFrame,
    optimizer: str,
    lookback: int = 252,
    rebalance: str = "M",
    cov_method: str = "ledoit_wolf",
    cost_bps: float = 10.0,
    periods_per_year: int = 252,
    min_history: Optional[int] = None,
    optimizer_kwargs: Optional[dict] = None,
    cov_kwargs: Optional[dict] = None,
    name: Optional[str] = None,
) -> BacktestResult:
    """Run a single walk-forward backtest.

    Parameters
    ----------
    returns : DataFrame of periodic simple returns (rows = dates, cols = assets)
    optimizer : key into :data:`portfolio_risk.optimizers.OPTIMIZERS`
    lookback : trailing window length used for estimation
    rebalance : one of D/W/M/Q/Y
    cov_method : key into :data:`portfolio_risk.covariance.ESTIMATORS`
    cost_bps : one-way transaction cost in basis points of turnover
    """
    optimizer_kwargs = optimizer_kwargs or {}
    cov_kwargs = cov_kwargs or {}
    step = REBALANCE_RULES[rebalance]
    min_history = min_history or lookback
    name = name or optimizer

    dates = returns.index
    n = len(dates)
    assets = returns.columns

    weight_history: dict = {}
    port_returns = pd.Series(0.0, index=dates)
    gross_returns = pd.Series(0.0, index=dates)
    turnover_history: dict = {}

    current_w = pd.Series(0.0, index=assets)
    prev_w = pd.Series(0.0, index=assets)
    cost_rate = cost_bps / 1e4

    # iterate day by day, rebalance on the schedule
    next_rebalance = min_history
    for t in range(min_history, n):
        date = dates[t]

        # rebalance using data strictly before today
        if t >= next_rebalance:
            window = returns.iloc[t - lookback : t]
            cov = cov_mod.estimate(cov_method, window, periods_per_year=periods_per_year, **cov_kwargs)
            cov = cov_mod.nearest_psd(cov)
            needs_mu = optimizer in {"max_sharpe", "mean_variance", "black_litterman"}
            mu = _expected_returns(window, periods_per_year) if needs_mu else None
            target_w = opt_mod.build(optimizer, mu, cov, **optimizer_kwargs)
            target_w = target_w.reindex(assets).fillna(0.0)

            turnover = float(np.abs(target_w - current_w).sum()) / 2.0
            turnover_history[date] = turnover
            weight_history[date] = target_w.copy()

            current_w = target_w
            prev_w = target_w.copy()
            next_rebalance = t + step

        # realized return for the day with weights set at the last rebalance
        day_ret = returns.iloc[t]
        gross = float((current_w * day_ret).sum())
        gross_returns.iloc[t] = gross

        # charge cost on the rebalance day only
        cost = cost_rate * turnover_history.get(date, 0.0)
        port_returns.iloc[t] = gross - cost

        # let weights drift with the day's returns
        grown = current_w * (1 + day_ret)
        total = grown.sum()
        if total != 0:
            current_w = grown / total

    port_returns = port_returns.iloc[min_history:]
    gross_returns = gross_returns.iloc[min_history:]
    weights = pd.DataFrame(weight_history).T
    turnover = pd.Series(turnover_history)

    return BacktestResult(
        returns=port_returns,
        gross_returns=gross_returns,
        weights=weights,
        turnover=turnover,
        name=name,
    )


def run_many(
    returns: pd.DataFrame,
    optimizers: list[str],
    **kwargs,
) -> dict[str, BacktestResult]:
    """Run several optimizers on the same data and return a dict of results."""
    return {opt: run_backtest(returns, opt, name=opt, **kwargs) for opt in optimizers}
