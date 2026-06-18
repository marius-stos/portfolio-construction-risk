"""Performance metrics computed from a realized return series."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .risk import max_drawdown

TRADING_DAYS = 252


def annualized_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return np.nan
    growth = (1 + r).prod()
    return float(growth ** (periods_per_year / len(r)) - 1)


def annualized_vol(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    return float(returns.dropna().std() * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, rf: float = 0.0, periods_per_year: int = TRADING_DAYS) -> float:
    r = returns.dropna()
    excess = r - rf / periods_per_year
    vol = excess.std()
    if vol == 0:
        return np.nan
    return float(excess.mean() / vol * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, rf: float = 0.0, periods_per_year: int = TRADING_DAYS) -> float:
    r = returns.dropna()
    excess = r - rf / periods_per_year
    downside = excess[excess < 0]
    dd = np.sqrt((downside ** 2).mean()) if len(downside) else np.nan
    if not dd or np.isnan(dd):
        return np.nan
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def calmar(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    mdd = max_drawdown(returns)
    if mdd == 0:
        return np.nan
    return float(annualized_return(returns, periods_per_year) / abs(mdd))


def summary(
    returns: pd.Series,
    rf: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
    turnover: float | None = None,
) -> dict:
    out = {
        "ann_return": annualized_return(returns, periods_per_year),
        "ann_vol": annualized_vol(returns, periods_per_year),
        "sharpe": sharpe(returns, rf, periods_per_year),
        "sortino": sortino(returns, rf, periods_per_year),
        "calmar": calmar(returns, periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "hit_rate": float((returns.dropna() > 0).mean()),
    }
    if turnover is not None:
        out["avg_turnover"] = turnover
    return out


def summary_table(results: dict[str, pd.Series], **kwargs) -> pd.DataFrame:
    """Build a comparison table from a mapping of label -> return series."""
    rows = {name: summary(r, **kwargs) for name, r in results.items()}
    return pd.DataFrame(rows).T
