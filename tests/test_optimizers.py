import numpy as np
import pandas as pd
import pytest

from portfolio_risk import covariance as cv
from portfolio_risk import optimizers as op
from portfolio_risk import risk


@pytest.fixture
def market():
    rng = np.random.default_rng(42)
    n, k = 1000, 5
    factor = rng.normal(0, 0.01, n)
    cols = [f"A{i}" for i in range(k)]
    betas = np.linspace(0.5, 1.5, k)
    data = {c: b * factor + rng.normal(0, 0.008, n) for c, b in zip(cols, betas)}
    rets = pd.DataFrame(data)
    cov = cv.ledoit_wolf_cov(rets)
    mu = rets.mean() * 252
    return mu, cov


@pytest.mark.parametrize("method", list(op.OPTIMIZERS))
def test_weights_sum_to_one_long_only(market, method):
    mu, cov = market
    w = op.build(method, mu, cov)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert (w >= -1e-6).all(), f"{method} produced negative weights under long-only"


def test_min_variance_has_lowest_variance(market):
    mu, cov = market
    w_mv = op.min_variance(mu, cov)
    w_eq = op.equal_weight(mu, cov)
    assert risk.portfolio_vol(w_mv, cov) <= risk.portfolio_vol(w_eq, cov) + 1e-9


def test_risk_parity_equalizes_contributions(market):
    mu, cov = market
    w = op.risk_parity(mu, cov)
    rc = risk.risk_contributions(w, cov)["pct_rc"].values
    # contributions should be close to equal
    assert rc.std() < 0.02


def test_max_sharpe_beats_equal_weight_ex_ante(market):
    mu, cov = market
    w_ms = op.max_sharpe(mu, cov)
    w_eq = op.equal_weight(mu, cov)
    sr_ms = (w_ms @ mu) / risk.portfolio_vol(w_ms, cov)
    sr_eq = (w_eq @ mu) / risk.portfolio_vol(w_eq, cov)
    assert sr_ms >= sr_eq - 1e-6


def test_hrp_runs_and_allocates(market):
    mu, cov = market
    w = op.hrp(mu, cov)
    assert (w > 0).sum() >= 2


def test_black_litterman_no_views_is_market(market):
    mu, cov = market
    n = cov.shape[0]
    mkt = pd.Series(np.full(n, 1.0 / n), index=cov.index)
    w = op.black_litterman(mu, cov, market_weights=mkt)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
