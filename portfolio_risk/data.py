"""Data loading and the default research universe.

Prices come from Yahoo Finance via ``yfinance``. The default universe is a set
of liquid US sector / asset-class ETFs that spans equities, bonds, commodities
and real estate — diverse enough that correlation structure and risk-based
allocation actually matter.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

# Sector + cross-asset ETFs: a deliberately diversified, low-survivorship-bias set
DEFAULT_UNIVERSE = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLE": "Energy",
    "XLV": "Health Care",
    "XLI": "Industrials",
    "XLY": "Cons. Discretionary",
    "XLP": "Cons. Staples",
    "XLU": "Utilities",
    "XLB": "Materials",
    "TLT": "Long Treasuries",
    "IEF": "7-10y Treasuries",
    "GLD": "Gold",
    "DBC": "Commodities",
    "VNQ": "Real Estate",
}


def download_prices(
    tickers: list[str],
    start: str = "2007-01-01",
    end: str | None = None,
    cache: str | None = None,
) -> pd.DataFrame:
    """Download adjusted close prices; optionally cache to a parquet/csv path."""
    if cache and os.path.exists(cache):
        if cache.endswith(".parquet"):
            return pd.read_parquet(cache)
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    import yfinance as yf

    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=True, progress=False
    )
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    prices = prices.dropna(how="all").ffill().dropna()
    prices = prices[[t for t in tickers if t in prices.columns]]

    if cache:
        if cache.endswith(".parquet"):
            prices.to_parquet(cache)
        else:
            prices.to_csv(cache)
    return prices


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="all")


def load_universe(
    start: str = "2007-01-01",
    end: str | None = None,
    cache: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience loader: returns (prices, returns) for the default universe."""
    prices = download_prices(list(DEFAULT_UNIVERSE), start=start, end=end, cache=cache)
    return prices, to_returns(prices)
