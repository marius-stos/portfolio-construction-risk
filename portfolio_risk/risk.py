"""Ex-ante and ex-post risk analytics.

Ex-ante (from weights + covariance): portfolio volatility, marginal and
percentage risk contributions, diversification ratio, effective number of bets.

Ex-post (from a realized return series): historical and parametric VaR/CVaR,
maximum drawdown.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# ex-ante (weights + covariance)
# --------------------------------------------------------------------------- #
def portfolio_vol(weights: pd.Series, cov: pd.DataFrame) -> float:
    w = weights.reindex(cov.index).fillna(0.0).values
    return float(np.sqrt(w @ cov.values @ w))


def risk_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.DataFrame:
    """Per-asset absolute and percentage contribution to portfolio volatility."""
    w = weights.reindex(cov.index).fillna(0.0).values
    S = cov.values
    vol = np.sqrt(w @ S @ w)
    if vol == 0:
        zeros = np.zeros_like(w)
        return pd.DataFrame(
            {"weight": w, "mrc": zeros, "rc": zeros, "pct_rc": zeros}, index=cov.index
        )
    mrc = S @ w / vol               # marginal contribution to risk
    rc = w * mrc                    # absolute contribution (sums to vol)
    pct = rc / vol
    return pd.DataFrame(
        {"weight": w, "mrc": mrc, "rc": rc, "pct_rc": pct}, index=cov.index
    )


def diversification_ratio(weights: pd.Series, cov: pd.DataFrame) -> float:
    """Weighted average of asset vols divided by portfolio vol (>= 1)."""
    w = weights.reindex(cov.index).fillna(0.0).values
    sigma = np.sqrt(np.diag(cov.values))
    weighted_avg_vol = w @ sigma
    port_vol = np.sqrt(w @ cov.values @ w)
    return float(weighted_avg_vol / port_vol) if port_vol > 0 else np.nan


def effective_number_of_bets(weights: pd.Series, cov: pd.DataFrame) -> float:
    """ENB via the entropy of percentage risk contributions."""
    rc = risk_contributions(weights, cov)["pct_rc"].values
    rc = rc[rc > 0]
    if len(rc) == 0:
        return np.nan
    entropy = -np.sum(rc * np.log(rc))
    return float(np.exp(entropy))


# --------------------------------------------------------------------------- #
# ex-post (realized returns)
# --------------------------------------------------------------------------- #
def historical_var(returns: pd.Series, alpha: float = 0.95) -> float:
    """Historical VaR as a positive loss number at confidence ``alpha``."""
    return float(-np.percentile(returns.dropna(), (1 - alpha) * 100))


def historical_cvar(returns: pd.Series, alpha: float = 0.95) -> float:
    """Expected shortfall: average loss beyond the historical VaR."""
    r = returns.dropna()
    var = -np.percentile(r, (1 - alpha) * 100)
    tail = r[r <= -var]
    return float(-tail.mean()) if len(tail) else var


def parametric_var(returns: pd.Series, alpha: float = 0.95) -> float:
    """Gaussian VaR from the sample mean and standard deviation."""
    r = returns.dropna()
    z = norm.ppf(1 - alpha)
    return float(-(r.mean() + z * r.std()))


def drawdown_series(returns: pd.Series) -> pd.Series:
    equity = (1 + returns.fillna(0)).cumprod()
    peak = equity.cummax()
    return equity / peak - 1.0


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown_series(returns).min())
