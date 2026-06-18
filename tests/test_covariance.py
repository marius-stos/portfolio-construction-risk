import numpy as np
import pandas as pd
import pytest

from portfolio_risk import covariance as cv


@pytest.fixture
def returns():
    rng = np.random.default_rng(0)
    n, k = 800, 6
    factor = rng.normal(0, 0.01, n)
    data = {f"A{i}": 0.5 * factor + rng.normal(0, 0.01, n) for i in range(k)}
    return pd.DataFrame(data)


@pytest.mark.parametrize("method", list(cv.ESTIMATORS))
def test_estimators_symmetric_psd(returns, method):
    cov = cv.estimate(method, returns)
    assert cov.shape == (6, 6)
    assert np.allclose(cov.values, cov.values.T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(cov.values)
    assert eigvals.min() > -1e-8


def test_annualization_scales(returns):
    daily = returns.cov().values
    ann = cv.sample_cov(returns).values
    assert np.allclose(ann, daily * 252)


def test_to_correlation_unit_diagonal(returns):
    corr = cv.to_correlation(cv.sample_cov(returns))
    assert np.allclose(np.diag(corr.values), 1.0)
    assert corr.values.max() <= 1.0 + 1e-9


def test_ewma_recency(returns):
    # an EWMA cov should differ from the equally-weighted sample cov
    s = cv.sample_cov(returns).values
    e = cv.ewma_cov(returns, halflife=30).values
    assert not np.allclose(s, e)
