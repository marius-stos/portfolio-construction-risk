# Portfolio Construction & Risk

A from-scratch Python library for **portfolio construction and risk management**, with a
walk-forward backtest engine and an interactive dashboard. It implements the allocation
methods a multi-asset PM actually compares — equal weight, inverse vol, minimum variance,
maximum Sharpe, mean-variance, **risk parity (ERC)**, **Hierarchical Risk Parity (HRP)** and
**Black-Litterman** — on top of four covariance estimators (sample, EWMA, Ledoit-Wolf
shrinkage, RMT denoising).

The point of the project is not to find a magic strategy. It is to show, out-of-sample and
net of costs, *why* risk-based allocation beats naive mean-variance optimization — the
classic result that Markowitz weights are unstable when expected returns are estimated from
data.

```
┌── covariance ──┐   ┌── optimizers ──┐   ┌── risk ──┐   ┌── backtest ──┐
│ sample / ewma  │ → │ minvar  HRP    │ → │ VaR/CVaR │ → │ walk-forward │
│ ledoit-wolf    │   │ riskparity  BL │   │ risk RC  │   │ costs+drift  │
│ RMT denoise    │   │ maxsharpe ...  │   │ drawdown │   │ turnover     │
└────────────────┘   └────────────────┘   └──────────┘   └──────────────┘
```

## Results

Walk-forward backtest on a 14-asset cross-asset ETF universe (US sectors + Treasuries +
gold + commodities + REITs), monthly rebalancing, Ledoit-Wolf covariance, 252-day lookback,
10 bps one-way costs, 2011–2026 out-of-sample:

| Method | Ann. return | Ann. vol | Sharpe | Max DD | Avg turnover |
|---|---:|---:|---:|---:|---:|
| **Risk parity (ERC)** | 7.3% | 7.9% | **0.93** | −17.2% | 0.025 |
| Inverse vol | 8.9% | 10.2% | 0.89 | −24.0% | 0.019 |
| Hierarchical Risk Parity | 6.0% | 7.1% | 0.86 | −16.6% | 0.076 |
| Equal weight (1/N) | 10.0% | 12.0% | 0.86 | −28.2% | 0.017 |
| Minimum variance | 4.5% | 5.3% | 0.84 | −15.5% | 0.044 |
| Max Sharpe (tangency) | 9.3% | 11.9% | 0.81 | −20.5% | 0.247 |
| Mean-variance | 11.5% | 19.0% | **0.67** | −31.4% | 0.369 |

**Takeaways**

- **Risk-based methods win on Sharpe and drawdown.** Risk parity and HRP deliver the best
  risk-adjusted returns with the smallest drawdowns, while plain mean-variance — which
  needs expected returns as an input — is the *worst* Sharpe and by far the highest
  turnover. This is the estimation-error story: optimizing on noisy `mu` concentrates the
  portfolio and churns it.
- **1/N is a genuinely strong baseline** (DeMiguel, Garlappi & Uppal, 2009). Any method
  worth shipping has to beat it after costs — here only the risk-based ones do on Sharpe.
- **Turnover matters.** Max-Sharpe and mean-variance trade 10–15× more than risk parity;
  at realistic cost levels that gap compounds.

Re-run with your own parameters — the conclusions are stable across rebalance frequency and
covariance estimator.

![equity](output/equity.png)

## Methods

**Covariance** (`portfolio_risk/covariance.py`)
- `sample` — plain sample covariance
- `ewma` — exponentially-weighted (configurable half-life)
- `ledoit_wolf` — analytic shrinkage toward a structured target
- `denoised` — Marchenko-Pastur eigenvalue denoising (RMT)

**Optimizers** (`portfolio_risk/optimizers.py`)
- `equal_weight`, `inverse_vol` — closed-form baselines
- `min_variance`, `max_sharpe`, `mean_variance` — convex SLSQP, long-only with bounds
- `risk_parity` — equal risk contribution (ERC)
- `hrp` — Hierarchical Risk Parity: tree clustering → quasi-diagonalization → recursive
  bisection, no matrix inversion (López de Prado, 2016)
- `black_litterman` — market-implied equilibrium returns + optional views → mean-variance

**Risk analytics** (`portfolio_risk/risk.py`)
- Ex-ante: portfolio vol, marginal & percentage **risk contributions**, diversification
  ratio, effective number of bets
- Ex-post: historical / parametric **VaR & CVaR**, maximum drawdown

**Backtest** (`portfolio_risk/backtest.py`) — walk-forward rebalancing with trailing-window
estimation (no look-ahead), weight drift between rebalances, transaction costs on turnover.

## Install

```bash
git clone https://github.com/marius-stos/portfolio-construction-risk.git
cd portfolio-construction-risk
pip install -r requirements.txt
```

## Usage

Library:

```python
from portfolio_risk import data, backtest, metrics, optimizers, covariance, risk

prices, rets = data.load_universe(start="2010-01-01")

# one portfolio from the latest estimate
cov = covariance.ledoit_wolf_cov(rets.tail(252))
w   = optimizers.risk_parity(None, cov)
print(risk.risk_contributions(w, cov))

# full walk-forward comparison
results = backtest.run_many(rets, ["equal_weight", "risk_parity", "hrp", "min_variance"])
print(metrics.summary_table({k: v.returns for k, v in results.items()}))
```

Reproduce the headline table and charts:

```bash
python scripts/run_backtest.py --start 2008-01-01 --rebalance M --cost-bps 10
```

Interactive dashboard (select methods, rebalance frequency, covariance estimator, costs):

```bash
python dashboard/app.py        # http://127.0.0.1:8050
```

## Tests

```bash
pytest -q
```

25 tests cover estimator PSD-ness, weight constraints, the min-variance / max-Sharpe
optimality properties, ERC risk-contribution equalization, and VaR ≤ CVaR.

## References

- Markowitz (1952), *Portfolio Selection*
- DeMiguel, Garlappi, Uppal (2009), *Optimal Versus Naive Diversification*
- Ledoit & Wolf (2004), *Honey, I Shrunk the Sample Covariance Matrix*
- López de Prado (2016), *Building Diversified Portfolios that Outperform Out of Sample* (HRP)
- Black & Litterman (1992), *Global Portfolio Optimization*

## Disclaimer

Research and educational code. Backtested results are not indicative of future performance
and this is not investment advice.
