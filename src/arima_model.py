"""
arima_model.py
--------------
ARIMA-based time series forecasting with automatic order selection via AIC.
Includes stationarity testing, differencing, and rolling-window backtesting.

Author: Pradeep Jonnadula
"""

import warnings
import numpy as np
import pandas as pd
from itertools import product

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")


# ─── STATIONARITY TESTS ───────────────────────────────────────────────────────
def test_stationarity(series: pd.Series, verbose: bool = True) -> dict:
    """
    Run ADF and KPSS tests to determine if a series is stationary.

    A stationary series has constant mean and variance over time — a
    requirement for ARIMA. If non-stationary, we difference the series.

    Returns
    -------
    dict with keys: adf_pvalue, kpss_pvalue, is_stationary
    """
    # ADF test: H0 = unit root (non-stationary). p < 0.05 → reject → stationary
    adf_result  = adfuller(series.dropna(), autolag="AIC")
    adf_pvalue  = adf_result[1]

    # KPSS test: H0 = stationary. p < 0.05 → reject → non-stationary
    kpss_result = kpss(series.dropna(), regression="c", nlags="auto")
    kpss_pvalue = kpss_result[1]

    is_stationary = (adf_pvalue < 0.05) and (kpss_pvalue >= 0.05)

    if verbose:
        print(f"\n[ARIMA] Stationarity Tests")
        print(f"  ADF  p-value : {adf_pvalue:.4f}  {'✓ Stationary' if adf_pvalue < 0.05 else '✗ Non-stationary'}")
        print(f"  KPSS p-value : {kpss_pvalue:.4f}  {'✓ Stationary' if kpss_pvalue >= 0.05 else '✗ Non-stationary'}")
        print(f"  Conclusion   : {'STATIONARY ✓' if is_stationary else 'NON-STATIONARY → will difference'}")

    return {
        "adf_pvalue":    adf_pvalue,
        "kpss_pvalue":   kpss_pvalue,
        "is_stationary": is_stationary
    }


def find_integration_order(series: pd.Series, max_d: int = 2) -> int:
    """
    Find d (differencing order) by testing stationarity after each difference.
    """
    for d in range(max_d + 1):
        s = series.diff(d).dropna() if d > 0 else series
        result = test_stationarity(s, verbose=False)
        if result["is_stationary"]:
            print(f"[ARIMA] Integration order d = {d}")
            return d
    print(f"[ARIMA] Warning: could not achieve stationarity within d={max_d}")
    return max_d


# ─── AUTOMATIC ORDER SELECTION (AIC GRID SEARCH) ──────────────────────────────
def select_arima_order(
    train: pd.Series,
    p_range: range = range(0, 4),
    q_range: range = range(0, 4),
    d: int = None
) -> tuple:
    """
    Grid search over (p, d, q) orders and return the one with lowest AIC.

    AIC (Akaike Information Criterion) penalises model complexity while
    rewarding goodness-of-fit — a standard technique in time-series research.

    Parameters
    ----------
    train   : training series
    p_range : autoregressive orders to try
    q_range : moving-average orders to try
    d       : differencing order (auto-detected if None)

    Returns
    -------
    best_order : (p, d, q) tuple
    """
    if d is None:
        d = find_integration_order(train)

    best_aic   = np.inf
    best_order = (1, d, 1)
    results    = []

    print(f"\n[ARIMA] Grid search over p∈{list(p_range)}, q∈{list(q_range)}, d={d}...")

    for p, q in product(p_range, q_range):
        if p == 0 and q == 0:
            continue
        try:
            model = ARIMA(train, order=(p, d, q))
            fit   = model.fit()
            results.append({"p": p, "d": d, "q": q, "AIC": fit.aic})
            if fit.aic < best_aic:
                best_aic   = fit.aic
                best_order = (p, d, q)
        except Exception:
            pass

    df_results = pd.DataFrame(results).sort_values("AIC").head(5)
    print(f"[ARIMA] Top 5 orders by AIC:\n{df_results.to_string(index=False)}")
    print(f"[ARIMA] Selected order: {best_order}  (AIC = {best_aic:.2f})")

    return best_order


# ─── ARIMA MODEL CLASS ────────────────────────────────────────────────────────
class ARIMAForecaster:
    """
    Wraps statsmodels ARIMA with automatic order selection, fitting,
    multi-step forecasting, and rolling-window backtesting.
    """

    def __init__(self, order: tuple = None, auto_select: bool = True):
        self.order       = order
        self.auto_select = auto_select
        self.model_fit   = None
        self.train_data  = None

    def fit(self, train: pd.Series) -> "ARIMAForecaster":
        """Fit ARIMA to training data."""
        self.train_data = train

        if self.auto_select or self.order is None:
            self.order = select_arima_order(train)

        print(f"\n[ARIMA] Fitting ARIMA{self.order} on {len(train)} training points...")
        model          = ARIMA(train, order=self.order)
        self.model_fit = model.fit()
        print(f"[ARIMA] ✓ Fit complete. AIC={self.model_fit.aic:.2f}")
        print(self.model_fit.summary().tables[0])

        return self

    def forecast(self, steps: int) -> pd.Series:
        """
        Generate h-step-ahead forecast.

        Returns a pd.Series with a DatetimeIndex extending beyond the
        training period.
        """
        assert self.model_fit is not None, "Call .fit() before .forecast()"

        fc      = self.model_fit.forecast(steps=steps)
        fc_conf = self.model_fit.get_forecast(steps=steps).conf_int()

        # Build a proper date index continuing from training end
        last_date  = self.train_data.index[-1]
        freq       = pd.infer_freq(self.train_data.index)
        if freq is None:
            freq = "B"   # business day fallback
        future_idx = pd.date_range(start=last_date, periods=steps + 1, freq=freq)[1:]

        forecast_series = pd.Series(fc.values, index=future_idx, name="ARIMA_Forecast")

        self._last_forecast      = forecast_series
        self._last_conf          = fc_conf.set_index(future_idx)
        self._last_forecast_conf = self._last_conf

        return forecast_series

    def rolling_backtest(
        self,
        series: pd.Series,
        train_size: int,
        horizon: int = 1
    ) -> pd.DataFrame:
        """
        Walk-forward (expanding window) validation.

        At each step we fit on all data up to time t, then forecast horizon=1
        step ahead and compare to the actual value. This is the gold-standard
        evaluation for time-series models — avoids look-ahead bias completely.

        Returns
        -------
        pd.DataFrame with columns: actual, predicted, error, abs_pct_error
        """
        print(f"\n[ARIMA] Rolling backtest (train_size={train_size}, horizon={horizon})...")

        actuals    = []
        preds      = []
        dates      = []

        total_steps = len(series) - train_size
        for i in range(0, total_steps, horizon):
            window      = series.iloc[:train_size + i]
            target_idx  = train_size + i
            if target_idx >= len(series):
                break

            try:
                model = ARIMA(window, order=self.order)
                fit   = model.fit()
                pred  = fit.forecast(steps=horizon).iloc[-1]

                actuals.append(series.iloc[target_idx])
                preds.append(pred)
                dates.append(series.index[target_idx])

            except Exception:
                continue

        results = pd.DataFrame({
            "actual":         actuals,
            "predicted":      preds,
        }, index=dates)

        results["error"]          = results["actual"] - results["predicted"]
        results["abs_pct_error"]  = (results["error"].abs() / results["actual"]) * 100

        print(f"[ARIMA] Backtest complete: {len(results)} predictions")
        return results


# ─── QUICK TEST ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Simulate a simple AR(1) process to validate the code works
    np.random.seed(42)
    n      = 300
    series = pd.Series(
        np.cumsum(np.random.randn(n)) + 100,
        index=pd.date_range("2020-01-01", periods=n, freq="B")
    )

    train = series.iloc[:240]
    test  = series.iloc[240:]

    model = ARIMAForecaster(auto_select=True)
    model.fit(train)

    fc = model.forecast(steps=len(test))
    print("\nFirst 5 forecast values:")
    print(fc.head())
