import numpy as np
import pandas as pd
import pytest

from portfolio_risk import covariance as cv
from portfolio_risk import risk


@pytest.fixture
def setup():
    rng = np.random.default_rng(7)
    n, k = 1000, 4
    data = {f"A{i}": rng.normal(0.0003, 0.01 * (i + 1), n) for i in range(k)}
    rets = pd.DataFrame(data)
    cov = cv.sample_cov(rets)
    w = pd.Series(np.full(k, 1.0 / k), index=cov.index)
    return rets, cov, w


def test_risk_contributions_sum_to_vol(setup):
    _, cov, w = setup
    rc = risk.risk_contributions(w, cov)
    assert np.isclose(rc["rc"].sum(), risk.portfolio_vol(w, cov), atol=1e-9)
    assert np.isclose(rc["pct_rc"].sum(), 1.0, atol=1e-9)


def test_diversification_ratio_ge_one(setup):
    _, cov, w = setup
    assert risk.diversification_ratio(w, cov) >= 1.0 - 1e-9


def test_cvar_ge_var(setup):
    rets, _, _ = setup
    port = rets.mean(axis=1)
    var = risk.historical_var(port, 0.95)
    cvar = risk.historical_cvar(port, 0.95)
    assert cvar >= var - 1e-12


def test_max_drawdown_negative(setup):
    rets, _, _ = setup
    port = rets.mean(axis=1)
    assert risk.max_drawdown(port) <= 0.0


def test_effective_bets_bounded(setup):
    _, cov, w = setup
    enb = risk.effective_number_of_bets(w, cov)
    assert 1.0 - 1e-6 <= enb <= cov.shape[0] + 1e-6
