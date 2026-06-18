"""Portfolio construction methods.

Every optimizer has the same signature::

    weights = optimizer(mu, cov, **kwargs)

where ``mu`` is a Series of expected (annualized) returns (may be ``None`` for
risk-only methods), ``cov`` is an annualized covariance DataFrame, and the
return value is a weight Series indexed like ``cov`` that sums to 1.

Methods
-------
equal_weight        1/N benchmark
inverse_vol         weights proportional to 1/sigma_i
min_variance        global minimum-variance portfolio
max_sharpe          tangency portfolio (max ex-ante Sharpe)
mean_variance       max  mu'w - (delta/2) w'Sigma w
risk_parity         equal risk contribution (ERC)
hrp                 Hierarchical Risk Parity (Lopez de Prado 2016)
black_litterman     posterior-return mean-variance with views

Long-only with a full-investment constraint is the default; bounds are
configurable. Optimizers fall back gracefully to a feasible portfolio if the
numerical solver fails to converge.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _as_series(w: np.ndarray, index) -> pd.Series:
    return pd.Series(w, index=index, name="weight")


def _clean(w: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    w = np.where(np.abs(w) < floor, 0.0, w)
    s = w.sum()
    return w / s if s != 0 else np.full_like(w, 1.0 / len(w))


# --------------------------------------------------------------------------- #
# simple / closed-form
# --------------------------------------------------------------------------- #
def equal_weight(mu, cov, **kwargs) -> pd.Series:
    n = cov.shape[0]
    return _as_series(np.full(n, 1.0 / n), cov.index)


def inverse_vol(mu, cov, **kwargs) -> pd.Series:
    vol = np.sqrt(np.diag(cov.values))
    w = 1.0 / vol
    return _as_series(_clean(w / w.sum()), cov.index)


# --------------------------------------------------------------------------- #
# convex / numerical
# --------------------------------------------------------------------------- #
def _bounds(n: int, long_only: bool, w_max: float):
    lo = 0.0 if long_only else -w_max
    return tuple((lo, w_max) for _ in range(n))


def min_variance(mu, cov, long_only: bool = True, w_max: float = 1.0, **kwargs) -> pd.Series:
    n = cov.shape[0]
    S = cov.values
    w0 = np.full(n, 1.0 / n)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    res = minimize(
        lambda w: w @ S @ w,
        w0,
        method="SLSQP",
        bounds=_bounds(n, long_only, w_max),
        constraints=cons,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    w = res.x if res.success else w0
    return _as_series(_clean(w), cov.index)


def max_sharpe(
    mu, cov, rf: float = 0.0, long_only: bool = True, w_max: float = 1.0, **kwargs
) -> pd.Series:
    if mu is None:
        raise ValueError("max_sharpe requires expected returns mu")
    n = cov.shape[0]
    S = cov.values
    excess = mu.values - rf
    w0 = np.full(n, 1.0 / n)

    def neg_sharpe(w):
        ret = w @ excess
        vol = np.sqrt(w @ S @ w)
        return -ret / vol if vol > 0 else 0.0

    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    res = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=_bounds(n, long_only, w_max),
        constraints=cons,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    w = res.x if res.success else w0
    return _as_series(_clean(w), cov.index)


def mean_variance(
    mu,
    cov,
    risk_aversion: float = 3.0,
    long_only: bool = True,
    w_max: float = 1.0,
    **kwargs,
) -> pd.Series:
    """Maximize ``mu'w - (delta/2) w'Sigma w``."""
    if mu is None:
        raise ValueError("mean_variance requires expected returns mu")
    n = cov.shape[0]
    S = cov.values
    m = mu.values
    w0 = np.full(n, 1.0 / n)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    res = minimize(
        lambda w: -(w @ m) + 0.5 * risk_aversion * (w @ S @ w),
        w0,
        method="SLSQP",
        bounds=_bounds(n, long_only, w_max),
        constraints=cons,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    w = res.x if res.success else w0
    return _as_series(_clean(w), cov.index)


# --------------------------------------------------------------------------- #
# risk parity / ERC
# --------------------------------------------------------------------------- #
def risk_parity(mu, cov, w_max: float = 1.0, **kwargs) -> pd.Series:
    """Equal Risk Contribution portfolio.

    Minimizes the dispersion of percentage risk contributions so each asset
    contributes the same share of total portfolio variance. Long-only by
    construction.
    """
    n = cov.shape[0]
    S = cov.values
    w0 = np.full(n, 1.0 / n)

    def objective(w):
        port_var = w @ S @ w
        mrc = S @ w                      # marginal risk contribution
        rc = w * mrc                     # absolute risk contribution
        target = port_var / n
        return np.sum((rc - target) ** 2)

    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    res = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=tuple((1e-6, w_max) for _ in range(n)),
        constraints=cons,
        options={"maxiter": 2000, "ftol": 1e-14},
    )
    w = res.x if res.success else w0
    return _as_series(_clean(w), cov.index)


# --------------------------------------------------------------------------- #
# Hierarchical Risk Parity
# --------------------------------------------------------------------------- #
def _hrp_cluster_var(cov: np.ndarray, items: np.ndarray) -> float:
    sub = cov[np.ix_(items, items)]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def _hrp_quasi_diag(link: np.ndarray) -> list:
    link = link.astype(int)
    n = link[-1, 3]
    order = [link[-1, 0], link[-1, 1]]
    # expand clusters into their constituent leaves
    while max(order) >= n - 1 + 1 if False else True:
        new = []
        changed = False
        for it in order:
            if it >= n:
                row = link[it - n]
                new.extend([row[0], row[1]])
                changed = True
            else:
                new.append(it)
        order = new
        if not changed:
            break
    return [int(i) for i in order]


def hrp(mu, cov, **kwargs) -> pd.Series:
    """Hierarchical Risk Parity (Lopez de Prado, 2016).

    Three stages: (1) tree clustering on the correlation-distance matrix,
    (2) quasi-diagonalization to put similar assets next to each other,
    (3) recursive bisection allocating inverse-variance weight across clusters.
    No matrix inversion, so it is robust to ill-conditioned covariance.
    """
    S = cov.values
    d = np.sqrt(np.diag(S))
    corr = S / np.outer(d, d)
    corr = np.clip(corr, -1, 1)

    dist = np.sqrt(0.5 * (1 - corr))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method="single")
    sort_ix = _hrp_quasi_diag(link)

    weights = pd.Series(1.0, index=sort_ix)
    clusters = [sort_ix]
    while clusters:
        clusters = [
            c[j:k]
            for c in clusters
            for j, k in ((0, len(c) // 2), (len(c) // 2, len(c)))
            if len(c) > 1
        ]
        for i in range(0, len(clusters), 2):
            left = np.array(clusters[i])
            right = np.array(clusters[i + 1])
            var_left = _hrp_cluster_var(S, left)
            var_right = _hrp_cluster_var(S, right)
            alpha = 1 - var_left / (var_left + var_right)
            weights[left] *= alpha
            weights[right] *= 1 - alpha

    weights = weights.sort_index()
    weights.index = cov.index
    return _as_series(_clean(weights.values), cov.index)


# --------------------------------------------------------------------------- #
# Black-Litterman
# --------------------------------------------------------------------------- #
def black_litterman(
    mu,
    cov,
    market_weights: Optional[pd.Series] = None,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    P: Optional[np.ndarray] = None,
    Q: Optional[np.ndarray] = None,
    omega: Optional[np.ndarray] = None,
    rf: float = 0.0,
    long_only: bool = True,
    w_max: float = 1.0,
    **kwargs,
) -> pd.Series:
    """Black-Litterman posterior returns, then mean-variance allocation.

    With no views (``P``/``Q`` ``None``) the posterior collapses to the
    market-implied equilibrium returns and the result is the reverse-optimized
    market portfolio. Provide ``P`` (k x n picking matrix) and ``Q`` (k views)
    to tilt the posterior; ``omega`` defaults to view uncertainty proportional
    to ``tau * P Sigma P'``.
    """
    S = cov.values
    n = S.shape[0]
    if market_weights is None:
        w_mkt = np.full(n, 1.0 / n)
    else:
        w_mkt = market_weights.reindex(cov.index).fillna(0.0).values
        w_mkt = w_mkt / w_mkt.sum()

    # reverse optimization: implied equilibrium excess returns
    pi = risk_aversion * S @ w_mkt

    if P is None or Q is None:
        post = pi
    else:
        P = np.atleast_2d(P)
        Q = np.atleast_1d(Q).astype(float)
        tau_S = tau * S
        if omega is None:
            omega = np.diag(np.diag(P @ tau_S @ P.T))
        inv_tau_S = np.linalg.inv(tau_S)
        inv_omega = np.linalg.inv(omega)
        post_cov = np.linalg.inv(inv_tau_S + P.T @ inv_omega @ P)
        post = post_cov @ (inv_tau_S @ pi + P.T @ inv_omega @ Q)

    mu_bl = pd.Series(post + rf, index=cov.index)
    return mean_variance(
        mu_bl, cov, risk_aversion=risk_aversion, long_only=long_only, w_max=w_max
    )


OPTIMIZERS = {
    "equal_weight": equal_weight,
    "inverse_vol": inverse_vol,
    "min_variance": min_variance,
    "max_sharpe": max_sharpe,
    "mean_variance": mean_variance,
    "risk_parity": risk_parity,
    "hrp": hrp,
    "black_litterman": black_litterman,
}


def build(method: str, mu, cov, **kwargs) -> pd.Series:
    if method not in OPTIMIZERS:
        raise KeyError(f"unknown optimizer {method!r}; choose from {list(OPTIMIZERS)}")
    return OPTIMIZERS[method](mu, cov, **kwargs)
