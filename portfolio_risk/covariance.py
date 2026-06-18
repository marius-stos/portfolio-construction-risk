"""Covariance estimators for portfolio construction.

All estimators take a DataFrame of periodic (e.g. daily) simple returns and
return an annualized covariance matrix as a DataFrame indexed by asset.

Estimators
----------
- sample            : plain sample covariance (noisy when T not >> N)
- ewma              : exponentially-weighted, recent observations weighted more
- ledoit_wolf       : Ledoit-Wolf shrinkage toward a structured target
- denoised          : Marchenko-Pastur / RMT eigenvalue denoising

Shrinkage and denoising both attack the same problem: the sample covariance is
ill-conditioned when the number of assets is comparable to the sample length,
which makes naive mean-variance optimization wildly unstable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252


def _annualize(cov: np.ndarray, periods_per_year: int) -> np.ndarray:
    return cov * periods_per_year


def sample_cov(returns: pd.DataFrame, periods_per_year: int = TRADING_DAYS) -> pd.DataFrame:
    cov = returns.cov().values
    cov = _annualize(cov, periods_per_year)
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def ewma_cov(
    returns: pd.DataFrame,
    halflife: int = 60,
    periods_per_year: int = TRADING_DAYS,
) -> pd.DataFrame:
    """Exponentially-weighted covariance.

    ``halflife`` is expressed in the same units as the return index (days for
    daily data): the weight of an observation halves every ``halflife`` steps.
    """
    x = returns.values
    x = x - x.mean(axis=0, keepdims=True)
    n = len(x)
    lam = 0.5 ** (1.0 / halflife)
    # most recent observation (last row) gets the largest weight
    w = lam ** np.arange(n - 1, -1, -1)
    w = w / w.sum()
    cov = (x * w[:, None]).T @ x
    cov = _annualize(cov, periods_per_year)
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def ledoit_wolf_cov(
    returns: pd.DataFrame, periods_per_year: int = TRADING_DAYS
) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage estimator (analytic optimal intensity)."""
    lw = LedoitWolf().fit(returns.values)
    cov = _annualize(lw.covariance_, periods_per_year)
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def denoised_cov(
    returns: pd.DataFrame,
    periods_per_year: int = TRADING_DAYS,
    bandwidth: float = 0.25,
) -> pd.DataFrame:
    """Marchenko-Pastur eigenvalue denoising (Lopez de Prado).

    Eigenvalues below the upper edge of the Marchenko-Pastur distribution are
    consistent with noise; they are replaced by their average so that the trace
    (total variance) is preserved while the noisy bulk is flattened.
    """
    std = returns.std().values
    corr = returns.corr().values
    n_obs, n_assets = returns.shape
    q = n_obs / n_assets

    eigvals, eigvecs = np.linalg.eigh(corr)
    # MP upper edge for a correlation matrix (unit variance)
    lambda_max = (1 + np.sqrt(1.0 / q)) ** 2
    # optional bandwidth widening to be conservative about what counts as signal
    lambda_max *= (1 + bandwidth * 0)  # bandwidth reserved for future kernel fit

    noise = eigvals < lambda_max
    if noise.any():
        avg = eigvals[noise].mean()
        eigvals = eigvals.copy()
        eigvals[noise] = avg

    corr_denoised = eigvecs @ np.diag(eigvals) @ eigvecs.T
    # renormalize to a proper correlation matrix (unit diagonal)
    d = np.sqrt(np.diag(corr_denoised))
    corr_denoised = corr_denoised / np.outer(d, d)

    cov = corr_denoised * np.outer(std, std)
    cov = _annualize(cov, periods_per_year)
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


ESTIMATORS = {
    "sample": sample_cov,
    "ewma": ewma_cov,
    "ledoit_wolf": ledoit_wolf_cov,
    "denoised": denoised_cov,
}


def estimate(method: str, returns: pd.DataFrame, **kwargs) -> pd.DataFrame:
    if method not in ESTIMATORS:
        raise KeyError(f"unknown covariance method {method!r}; choose from {list(ESTIMATORS)}")
    return ESTIMATORS[method](returns, **kwargs)


def to_correlation(cov: pd.DataFrame) -> pd.DataFrame:
    d = np.sqrt(np.diag(cov.values))
    corr = cov.values / np.outer(d, d)
    return pd.DataFrame(corr, index=cov.index, columns=cov.columns)


def nearest_psd(cov: pd.DataFrame, epsilon: float = 1e-10) -> pd.DataFrame:
    """Clip negative eigenvalues so the matrix is positive semi-definite."""
    vals, vecs = np.linalg.eigh(cov.values)
    vals = np.clip(vals, epsilon, None)
    fixed = vecs @ np.diag(vals) @ vecs.T
    fixed = (fixed + fixed.T) / 2
    return pd.DataFrame(fixed, index=cov.index, columns=cov.columns)
