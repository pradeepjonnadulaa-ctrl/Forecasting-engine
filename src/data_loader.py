"""
data_loader.py
--------------
Fetches and preprocesses stock/index price data using yfinance.
Handles caching, validation, and feature engineering.

Author: Pradeep Jonnadula
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta


# ─── CONSTANTS ────────────────────────────────────────────────────────────────
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

DEFAULT_TICKERS = {
    "Apple":       "AAPL",
    "Microsoft":   "MSFT",
    "Google":      "GOOGL",
    "Amazon":      "AMZN",
    "JPMorgan":    "JPM",
    "S&P 500":     "^GSPC",
    "NASDAQ":      "^IXIC",
    "Tesla":       "TSLA",
}


# ─── MAIN LOADER ─────────────────────────────────────────────────────────────
def fetch_stock_data(
    ticker: str,
    start: str = "2018-01-01",
    end: str   = None,
    use_cache: bool = True
) -> pd.DataFrame:
    """
    Download historical OHLCV data for a given ticker.

    Parameters
    ----------
    ticker    : str   — Yahoo Finance ticker symbol (e.g. 'AAPL', 'JPM')
    start     : str   — Start date in 'YYYY-MM-DD' format
    end       : str   — End date  in 'YYYY-MM-DD' format (defaults to today)
    use_cache : bool  — Load from local CSV cache if available

    Returns
    -------
    pd.DataFrame with columns: Open, High, Low, Close, Volume, Returns,
                                 Log_Returns, Rolling_Mean_20, Rolling_Std_20
    """
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    cache_file = os.path.join(CACHE_DIR, f"{ticker.replace('^','idx_')}_{start}_{end}.csv")

    # ── Try cache first ──────────────────────────────────────────────────────
    if use_cache and os.path.exists(cache_file):
        print(f"[data_loader] Loading {ticker} from cache...")
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        return df

    # ── Download from Yahoo Finance ──────────────────────────────────────────
    print(f"[data_loader] Downloading {ticker} from Yahoo Finance ({start} → {end})...")
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if raw.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol.")

    # ── Flatten multi-index columns if present ───────────────────────────────
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "Date"

    # ── Feature engineering ──────────────────────────────────────────────────
    df = _add_features(df)

    # ── Validate ─────────────────────────────────────────────────────────────
    _validate(df, ticker)

    # ── Cache to disk ─────────────────────────────────────────────────────────
    df.to_csv(cache_file)
    print(f"[data_loader] {len(df)} rows loaded. Cached to {cache_file}")

    return df


def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical and statistical features used by both ARIMA and LSTM."""
    df = df.copy()

    df["Returns"]          = df["Close"].pct_change()
    df["Log_Returns"]      = np.log(df["Close"] / df["Close"].shift(1))
    df["Rolling_Mean_20"]  = df["Close"].rolling(window=20).mean()
    df["Rolling_Std_20"]   = df["Close"].rolling(window=20).std()
    df["Rolling_Mean_50"]  = df["Close"].rolling(window=50).mean()
    df["Volatility_20"]    = df["Returns"].rolling(window=20).std() * np.sqrt(252)  # annualised

    # Drop rows where rolling features are NaN (first 50 rows)
    df.dropna(inplace=True)

    return df


def _validate(df: pd.DataFrame, ticker: str) -> None:
    """Basic data quality checks — raise on critical issues."""
    assert not df.empty, f"DataFrame for {ticker} is empty after preprocessing."
    assert df["Close"].isna().sum() == 0, "Close price has NaN values."
    assert (df["Close"] > 0).all(), "Close price contains non-positive values."
    assert df.index.is_monotonic_increasing, "Date index is not sorted ascending."
    print(f"[data_loader] ✓ Validation passed for {ticker}")


# ─── TRAIN / VAL / TEST SPLIT ─────────────────────────────────────────────────
def train_val_test_split(
    series: pd.Series,
    train_pct: float = 0.70,
    val_pct:   float = 0.15
) -> tuple:
    """
    Chronological split — NO shuffling (critical for time series).

    Returns
    -------
    (train, val, test) as pd.Series
    """
    n = len(series)
    train_end = int(n * train_pct)
    val_end   = int(n * (train_pct + val_pct))

    train = series.iloc[:train_end]
    val   = series.iloc[train_end:val_end]
    test  = series.iloc[val_end:]

    print(f"[data_loader] Split → Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return train, val, test


# ─── MINMAX SCALER (no sklearn dependency for LSTM) ──────────────────────────
def minmax_scale(series: pd.Series) -> tuple:
    """
    Scale series to [0, 1]. Returns (scaled_array, min_val, max_val).
    Pass min_val and max_val to inverse_scale() later.
    """
    min_val = series.min()
    max_val = series.max()
    scaled  = (series - min_val) / (max_val - min_val)
    return scaled.values, min_val, max_val


def inverse_scale(scaled: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """Reverse the minmax scaling to get original price values."""
    return scaled * (max_val - min_val) + min_val


# ─── QUICK TEST ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = fetch_stock_data("AAPL", start="2020-01-01")
    print(df.tail())
    train, val, test = train_val_test_split(df["Close"])
    print(f"Train range: {train.index[0].date()} → {train.index[-1].date()}")
    print(f"Test  range: {test.index[0].date()}  → {test.index[-1].date()}")
