"""End-to-end comparison of portfolio construction methods.

Downloads the default cross-asset ETF universe, runs a walk-forward backtest
for every optimizer, and writes a metrics table plus charts to ``output/``.

Usage::

    python scripts/run_backtest.py --start 2008-01-01 --rebalance M --cost-bps 10
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio_risk import backtest, data, metrics, plotting, risk  # noqa: E402

OUTPUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
DEFAULT_METHODS = [
    "equal_weight",
    "inverse_vol",
    "min_variance",
    "risk_parity",
    "hrp",
    "max_sharpe",
    "mean_variance",
    "black_litterman",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", default="2008-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--rebalance", default="M", choices=list(backtest.REBALANCE_RULES))
    p.add_argument("--lookback", type=int, default=252)
    p.add_argument("--cov-method", default="ledoit_wolf")
    p.add_argument("--cost-bps", type=float, default=10.0)
    p.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    args = p.parse_args()

    os.makedirs(OUTPUT, exist_ok=True)
    cache = os.path.join(OUTPUT, "prices.csv")

    print(f"Loading universe ({args.start} -> {args.end or 'today'}) ...")
    prices = data.download_prices(
        list(data.DEFAULT_UNIVERSE), start=args.start, end=args.end, cache=cache
    )
    rets = data.to_returns(prices)
    print(f"  {prices.shape[1]} assets, {len(prices)} days, "
          f"{prices.index[0].date()} -> {prices.index[-1].date()}")

    print("Running backtests ...")
    results = backtest.run_many(
        rets,
        args.methods,
        lookback=args.lookback,
        rebalance=args.rebalance,
        cov_method=args.cov_method,
        cost_bps=args.cost_bps,
    )

    # also benchmark a 60/40 (using SPY-like proxy XLK..., simply equal stocks vs bonds)
    table = metrics.summary_table(
        {name: res.returns for name, res in results.items()},
    )
    turnovers = {name: res.avg_turnover for name, res in results.items()}
    table["avg_turnover"] = pd.Series(turnovers)
    table = table.sort_values("sharpe", ascending=False)

    pd.set_option("display.float_format", lambda x: f"{x:0.3f}")
    print("\n=== Walk-forward results (net of costs) ===")
    print(table.to_string())
    table.to_csv(os.path.join(OUTPUT, "metrics.csv"))

    # charts
    plotting.plot_equity(results, path=os.path.join(OUTPUT, "equity.png"))
    plotting.plot_drawdown(results, path=os.path.join(OUTPUT, "drawdown.png"))

    # weight + risk snapshot for risk parity as an illustration
    rp = results.get("risk_parity")
    if rp is not None and not rp.weights.empty:
        rp_weights = rp.weights.rename(columns=data.DEFAULT_UNIVERSE)
        plotting.plot_weights(
            rp_weights, title="Risk parity weights over time",
            path=os.path.join(OUTPUT, "rp_weights.png"),
        )
        last_cov = backtest.cov_mod.estimate("ledoit_wolf", rets.iloc[-args.lookback:])
        last_w = rp.weights.iloc[-1]
        rc = risk.risk_contributions(last_w, last_cov).rename(index=data.DEFAULT_UNIVERSE)
        plotting.plot_risk_contributions(
            rc, title="Risk parity — latest risk contributions",
            path=os.path.join(OUTPUT, "rp_risk_contrib.png"),
        )

    print(f"\nWrote metrics + charts to {OUTPUT}/")


if __name__ == "__main__":
    main()
