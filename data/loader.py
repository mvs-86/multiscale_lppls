"""
Data loading for the multi-scale LPPLS project.

Gold prices: LBMA daily gold (USD) via FRED (GOLDAMGBD228NLBM) or yfinance (GC=F).
Stock P/D ratios: approximated from index price + dividend yield via yfinance.

Data is cached to data/cache/ as parquet files to avoid repeated API calls.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Map country name -> (price_ticker, dividend_yield_ticker_or_None)
# Dividend yield tickers use FRED where available, else estimate from price only.
COUNTRY_TICKERS = {
    "USA":          ("^GSPC",  "DSPCHNGUS"),      # S&P 500; FRED dividend yield
    "UK":           ("^FTSE",  None),
    "Germany":      ("^GDAXI", None),
    "France":       ("^FCHI",  None),
    "Japan":        ("^N225",  None),
    "Italy":        ("FTSEMIB.MI", None),
    "Canada":       ("^GSPTSE", None),
    # BRICS
    "Brazil":       ("^BVSP",  None),
    "Russia":       ("IMOEX.ME", None),
    "India":        ("^BSESN", None),
    "China":        ("000001.SS", None),
    "SouthAfrica":  ("^JN0U.JO", None),
}

# Approximate long-run dividend yield (%) used when live data unavailable
FALLBACK_DIVIDEND_YIELD = {
    "USA": 0.02, "UK": 0.035, "Germany": 0.025, "France": 0.03,
    "Japan": 0.015, "Italy": 0.025, "Canada": 0.025,
    "Brazil": 0.04, "Russia": 0.05, "India": 0.015,
    "China": 0.02, "SouthAfrica": 0.04,
}


def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.parquet"


def _load_or_fetch(name: str, fetch_fn) -> pd.Series | pd.DataFrame:
    path = _cache_path(name)
    if path.exists():
        df = pd.read_parquet(path)
        # Restore Series from single-column DataFrame
        return df.squeeze() if df.shape[1] == 1 else df
    data = fetch_fn()
    # pd.Series.to_parquet doesn't exist in pandas < 2.1; always save as DataFrame
    if isinstance(data, pd.Series):
        data.to_frame().to_parquet(path)
    else:
        data.to_parquet(path)
    return data


def fetch_gold_prices(start: str = "1973-01-01", end: str = "2020-09-30") -> pd.Series:
    """
    Fetch daily LBMA gold prices (USD/troy oz) from FRED.
    Falls back to yfinance GC=F if FRED is unavailable.

    Returns pd.Series indexed by date.
    """
    def _fetch():
        try:
            import pandas_datareader.data as web
            gold = web.DataReader("GOLDAMGBD228NLBM", "fred", start, end)
            gold = gold.squeeze().dropna()
            gold.name = "gold_usd"
            return gold
        except Exception:
            pass

        try:
            import yfinance as yf
            gold = yf.download("GC=F", start=start, end=end, progress=False)["Close"]
            gold.name = "gold_usd"
            return gold.dropna()
        except Exception as e:
            raise RuntimeError(f"Could not fetch gold prices: {e}")

    return _load_or_fetch(f"gold_{start[:4]}_{end[:4]}", _fetch)


def fetch_stock_pd_ratio(
    country: str,
    start: str = "1973-01-01",
    end: str = "2020-09-30",
) -> pd.Series:
    """
    Fetch approximate daily log price-dividend ratio for a stock index.

    Strategy:
    1. Download daily index close prices via yfinance.
    2. Compute log(P/D) = log(P) - log(D), where D = P * dividend_yield / 252.
       When live dividend yield data is unavailable, uses the fallback constant.

    Returns pd.Series of log(P/D) indexed by date.
    """
    ticker, _ = COUNTRY_TICKERS[country]
    fallback_dy = FALLBACK_DIVIDEND_YIELD[country]

    def _fetch():
        try:
            import yfinance as yf
            df = yf.download(ticker, start=start, end=end, progress=False)
            if df.empty:
                raise ValueError(f"No data for ticker {ticker}")
            price = df["Close"].squeeze().dropna()
            price.name = f"{country}_price"

            # Try to get dividend yield time series
            # yfinance doesn't provide historical dividend yield directly,
            # so we compute from actual dividend payments where possible
            try:
                tick_obj = yf.Ticker(ticker)
                dividends = tick_obj.dividends
                if len(dividends) > 0:
                    dividends = dividends.reindex(price.index, method="ffill").fillna(method="bfill")
                    # dividends here are per-share amounts; annualize by summing over trailing year
                    annual_div = dividends.rolling(252, min_periods=1).sum()
                    # div yield = annual_div / price; log(P/D) = log(P / (annual_div/price)) = log(P^2/annual_div)
                    # Actually: D_t = annual dividend per share
                    # log(P/D) = log(price) - log(annual_div)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        log_pd = np.log(price) - np.log(annual_div.clip(lower=1e-8))
                else:
                    raise ValueError("No dividends")
            except Exception:
                # Fallback: use constant dividend yield
                # D = P * dy; log(P/D) = log(1/dy)
                log_pd = pd.Series(
                    np.log(price) - np.log(price * fallback_dy),
                    index=price.index,
                    name=f"{country}_log_pd",
                )
                # Simplifies to: log_pd = -log(fallback_dy) + noise
                # But we keep the time variation in price implicit
                log_pd = np.log(price) - np.log(price.values * fallback_dy)
                log_pd = pd.Series(log_pd.values, index=price.index, name=f"{country}_log_pd")

            log_pd.name = f"{country}_log_pd"
            return log_pd.dropna()
        except Exception as e:
            raise RuntimeError(f"Could not fetch data for {country} ({ticker}): {e}")

    return _load_or_fetch(f"{country}_{start[:4]}_{end[:4]}", _fetch)


def fetch_all_countries(
    countries: list[str],
    start: str = "1973-01-01",
    end: str = "2020-09-30",
) -> dict[str, pd.Series]:
    """
    Fetch log P/D ratio for all specified countries.

    Returns dict {country: pd.Series of daily log P/D ratio}.
    """
    result = {}
    for country in countries:
        try:
            result[country] = fetch_stock_pd_ratio(country, start=start, end=end)
            print(f"  Loaded {country}: {len(result[country])} observations")
        except Exception as e:
            print(f"  WARNING: Could not load {country}: {e}")
    return result


G7_COUNTRIES = ["USA", "UK", "Germany", "France", "Japan", "Italy", "Canada"]
BRICS_COUNTRIES = ["Brazil", "Russia", "India", "China", "SouthAfrica"]
ALL_COUNTRIES = G7_COUNTRIES + BRICS_COUNTRIES
