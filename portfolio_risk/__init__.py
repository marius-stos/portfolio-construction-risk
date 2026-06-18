"""portfolio_risk — covariance estimation, portfolio construction and risk analytics.

Quick start
-----------
>>> from portfolio_risk import data, backtest, metrics
>>> prices, rets = data.load_universe(start="2010-01-01")
>>> results = backtest.run_many(
...     rets, ["equal_weight", "risk_parity", "hrp", "min_variance"]
... )
>>> table = metrics.summary_table({k: v.returns for k, v in results.items()})
"""
from . import backtest, covariance, data, metrics, optimizers, plotting, risk

__all__ = [
    "backtest",
    "covariance",
    "data",
    "metrics",
    "optimizers",
    "plotting",
    "risk",
]

__version__ = "0.1.0"
