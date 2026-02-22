"""
run_pipeline.py
---------------
End-to-end forecasting pipeline:
  1. Fetch data
  2. Split train / val / test (no leakage)
  3. Fit ARIMA (auto order selection via AIC)
  4. Fit LSTM  (with early stopping)
  5. Evaluate and compare models
  6. Save charts to outputs/

Run:  python run_pipeline.py --ticker AAPL --start 2019-01-01

Author: Pradeep Jonnadula
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader  import fetch_stock_data, train_val_test_split
from src.arima_model  import ARIMAForecaster
from src.lstm_model   import LSTMForecaster
from src.evaluator    import (
    compute_all_metrics,
    compare_models,
    plot_forecast_comparison,
    plot_metrics_summary
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run(ticker: str, start: str, forecast_days: int = 30):
    print("\n" + "=" * 60)
    print(f"  FINANCIAL FORECASTING PIPELINE")
    print(f"  Ticker: {ticker}  |  Start: {start}  |  Forecast: {forecast_days}d")
    print("=" * 60)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    df    = fetch_stock_data(ticker, start=start)
    close = df["Close"]

    print(f"\n[Pipeline] Data loaded: {len(close)} trading days")
    print(f"[Pipeline] Price range: ${close.min():.2f} → ${close.max():.2f}")

    # ── 2. Chronological split ────────────────────────────────────────────────
    train, val, test = train_val_test_split(close, train_pct=0.70, val_pct=0.15)
    # ARIMA uses train+val for fitting, test for evaluation
    arima_train = pd.concat([train, val])

    # ── 3. ARIMA ──────────────────────────────────────────────────────────────
    print("\n" + "-" * 40)
    print("  STEP 3: ARIMA Model")
    print("-" * 40)
    arima = ARIMAForecaster(auto_select=True)
    arima.fit(arima_train)
    arima_fc = arima.forecast(steps=len(test))

    # Align lengths
    n_eval       = min(len(test), len(arima_fc))
    arima_fc_val = arima_fc.iloc[:n_eval]
    test_aligned  = test.iloc[:n_eval]

    arima_metrics = compute_all_metrics(
        test_aligned.values,
        arima_fc_val.values,
        "ARIMA"
    )

    # ── 4. LSTM ───────────────────────────────────────────────────────────────
    print("\n" + "-" * 40)
    print("  STEP 4: LSTM Model")
    print("-" * 40)
    lstm = LSTMForecaster(
        lookback    = 60,
        horizon     = 1,
        units       = 64,
        dropout     = 0.20,
        epochs      = 100,
        batch_size  = 32
    )
    lstm.fit(train, val)
    lstm_fc = lstm.forecast(steps=len(test))

    n_eval_lstm = min(len(test), len(lstm_fc))
    lstm_fc_val = lstm_fc.iloc[:n_eval_lstm]

    lstm_metrics = compute_all_metrics(
        test_aligned.values[:n_eval_lstm],
        lstm_fc_val.values,
        "LSTM"
    )

    # ── 5. Compare ────────────────────────────────────────────────────────────
    print("\n" + "-" * 40)
    print("  STEP 5: Model Comparison")
    print("-" * 40)
    comparison = compare_models([arima_metrics, lstm_metrics])

    # Save comparison table as CSV
    csv_path = os.path.join(OUTPUT_DIR, f"{ticker}_model_comparison.csv")
    comparison.to_csv(csv_path)
    print(f"\n[Pipeline] Comparison table saved → {csv_path}")

    # ── 6. Charts ─────────────────────────────────────────────────────────────
    print("\n" + "-" * 40)
    print("  STEP 6: Saving Charts")
    print("-" * 40)

    chart_path   = os.path.join(OUTPUT_DIR, f"{ticker}_forecast_comparison.png")
    summary_path = os.path.join(OUTPUT_DIR, f"{ticker}_metrics_summary.png")

    plot_forecast_comparison(
        train        = close.iloc[-(len(test) * 3):],   # show recent history
        test         = test_aligned,
        arima_forecast = arima_fc_val,
        lstm_forecast  = lstm_fc_val,
        ticker       = ticker,
        save_path    = chart_path
    )

    plot_metrics_summary(comparison, save_path=summary_path)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print(f"  Charts  → {OUTPUT_DIR}/")
    print(f"  Results → {csv_path}")
    print("=" * 60)

    return {
        "arima_metrics": arima_metrics,
        "lstm_metrics":  lstm_metrics,
        "comparison":    comparison,
        "arima_forecast": arima_fc_val,
        "lstm_forecast":  lstm_fc_val,
    }


# ─── CLI ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Financial Forecasting Pipeline")
    parser.add_argument("--ticker", type=str, default="AAPL",       help="Stock ticker")
    parser.add_argument("--start",  type=str, default="2019-01-01", help="Start date")
    parser.add_argument("--days",   type=int, default=30,           help="Forecast horizon")
    args = parser.parse_args()

    run(ticker=args.ticker, start=args.start, forecast_days=args.days)
