"""
app/streamlit_app.py
--------------------
Interactive forecasting dashboard.
User selects a ticker, date range, and model — sees live forecast charts.

Run:  streamlit run app/streamlit_app.py

Author: Pradeep Jonnadula
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import fetch_stock_data, train_val_test_split
from src.arima_model import ARIMAForecaster
from src.lstm_model  import LSTMForecaster
from src.evaluator   import compute_all_metrics, compare_models


# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Financial Forecasting Engine",
    page_icon  = "📈",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# ─── CUSTOM CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(90deg, #1565C0, #0288D1);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background: #f0f4ff; border-radius: 10px;
        padding: 14px 18px; border-left: 4px solid #1565C0;
    }
    .winner-box {
        background: #e8f5e9; border-radius: 10px;
        padding: 14px 18px; border-left: 4px solid #2e7d32;
        font-weight: 700; font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    TICKERS = {
        "Apple (AAPL)":     "AAPL",
        "Microsoft (MSFT)": "MSFT",
        "JPMorgan (JPM)":   "JPM",
        "Google (GOOGL)":   "GOOGL",
        "Amazon (AMZN)":    "AMZN",
        "Tesla (TSLA)":     "TSLA",
        "S&P 500 (^GSPC)":  "^GSPC",
        "NASDAQ (^IXIC)":   "^IXIC",
    }

    ticker_label  = st.selectbox("📌 Select Stock / Index", list(TICKERS.keys()), index=2)
    ticker        = TICKERS[ticker_label]

    start_date    = st.date_input("📅 Start Date", value=pd.Timestamp("2019-01-01"))
    forecast_days = st.slider("🔮 Forecast Horizon (days)", min_value=5, max_value=90, value=30, step=5)

    st.markdown("---")
    st.markdown("### 🧠 Models")
    run_arima = st.checkbox("Run ARIMA",  value=True)
    run_lstm  = st.checkbox("Run LSTM",   value=True)

    st.markdown("---")
    st.markdown("### LSTM Settings")
    lookback = st.slider("Lookback Window (days)", 20, 120, 60, 10)
    epochs   = st.slider("Max Epochs",             20, 200, 100, 10)

    st.markdown("---")
    run_btn = st.button("🚀 Run Forecast", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown("""
    **Built by Pradeep Jonnadula**  
    MS CS (Data Science) · Bradley University  
    [GitHub](https://github.com/pradeepjonnadula) | [LinkedIn](https://linkedin.com/in/pradeepjonnadula)
    """)


# ─── MAIN PANEL ───────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">📈 Financial Time-Series Forecasting Engine</div>', unsafe_allow_html=True)
st.markdown("*Comparing ARIMA vs LSTM models on real stock data — by Pradeep Jonnadula*")
st.markdown("---")

if not run_btn:
    # Landing page
    col1, col2, col3 = st.columns(3)
    col1.markdown("### 🎯 What this does\nDownloads real stock price data and trains two forecasting models — ARIMA (statistical) and LSTM (deep learning) — then compares their accuracy.")
    col2.markdown("### ⚙️ How to use\n1. Pick a stock on the left\n2. Set your forecast horizon\n3. Click **Run Forecast**\n4. See results + model comparison")
    col3.markdown("### 🏆 Key metrics\n- **RMSE** — penalises big errors\n- **MAPE** — % error, scale-free\n- **Dir. Accuracy** — did it get UP/DOWN right?")

    st.info("👈 Select a ticker and click **Run Forecast** to begin.")
    st.stop()


# ─── RUN PIPELINE ─────────────────────────────────────────────────────────────
with st.spinner(f"Loading data for {ticker}..."):
    try:
        df    = fetch_stock_data(ticker, start=str(start_date))
        close = df["Close"]
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        st.stop()

train, val, test = train_val_test_split(close)
arima_train      = pd.concat([train, val])

# ── Show raw data overview ──────────────────────────────────────────────────
with st.expander("📊 Raw Data Overview", expanded=False):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Trading Days", len(close))
    col2.metric("Min Price",  f"${close.min():.2f}")
    col3.metric("Max Price",  f"${close.max():.2f}")
    col4.metric("Latest Close", f"${close.iloc[-1]:.2f}")
    st.line_chart(close)

results = {}

# ── ARIMA ────────────────────────────────────────────────────────────────────
if run_arima:
    with st.spinner("Fitting ARIMA model (auto order selection via AIC)..."):
        try:
            arima    = ARIMAForecaster(auto_select=True)
            arima.fit(arima_train)
            arima_fc = arima.forecast(steps=forecast_days)

            n        = min(forecast_days, len(test))
            arima_m  = compute_all_metrics(test.iloc[:n].values, arima_fc.iloc[:n].values, "ARIMA")
            results["ARIMA"] = {"forecast": arima_fc, "metrics": arima_m, "order": arima.order}
            st.success(f"✓ ARIMA{arima.order} fitted successfully")
        except Exception as e:
            st.error(f"ARIMA failed: {e}")

# ── LSTM ─────────────────────────────────────────────────────────────────────
if run_lstm:
    with st.spinner("Training LSTM model (this takes 1–2 minutes)..."):
        try:
            lstm    = LSTMForecaster(lookback=lookback, epochs=epochs)
            lstm.fit(train, val, verbose=0)
            lstm_fc = lstm.forecast(steps=forecast_days)

            n       = min(forecast_days, len(test))
            lstm_m  = compute_all_metrics(test.iloc[:n].values, lstm_fc.iloc[:n].values, "LSTM")
            results["LSTM"] = {"forecast": lstm_fc, "metrics": lstm_m}
            st.success("✓ LSTM trained successfully")
        except Exception as e:
            st.error(f"LSTM failed: {e}")

if not results:
    st.warning("No models ran. Enable at least one model in the sidebar.")
    st.stop()

# ── Forecast chart ────────────────────────────────────────────────────────────
st.markdown("## 🔮 Forecast Results")

fig, ax = plt.subplots(figsize=(13, 5))
history_window = close.iloc[-180:]
ax.plot(history_window.index, history_window.values,
        color="#1565C0", linewidth=1.8, label="Historical Price", alpha=0.85)
ax.plot(test.index[:forecast_days], test.values[:forecast_days],
        color="#2e7d32", linewidth=2.2, label="Actual (Test Period)", alpha=0.9)

palette = {"ARIMA": "#e53935", "LSTM": "#f57c00"}
styles  = {"ARIMA": "--",      "LSTM": "-."}
for name, res in results.items():
    ax.plot(res["forecast"].index, res["forecast"].values,
            color=palette[name], linewidth=2.0,
            linestyle=styles[name], label=f"{name} Forecast", alpha=0.9)

ax.axvline(test.index[0], color="gray", linestyle=":", alpha=0.5, linewidth=1.2)
ax.set_title(f"{ticker} — {forecast_days}-Day Forecast", fontsize=14, fontweight="bold")
ax.set_ylabel("Price (USD)")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.25)
plt.tight_layout()
st.pyplot(fig)
plt.close()

# ── Metrics comparison ────────────────────────────────────────────────────────
st.markdown("## 📊 Model Performance Metrics")

metric_cols = st.columns(len(results))
for i, (name, res) in enumerate(results.items()):
    m = res["metrics"]
    with metric_cols[i]:
        st.markdown(f"### {name}")
        st.metric("RMSE",              f"{m['RMSE']:.3f}")
        st.metric("MAE",               f"{m['MAE']:.3f}")
        st.metric("MAPE (%)",          f"{m['MAPE (%)']:.2f}%")
        st.metric("Dir. Accuracy (%)", f"{m['Dir. Acc (%)']:.1f}%")

# ── Winner ────────────────────────────────────────────────────────────────────
if len(results) == 2:
    arima_rmse = results["ARIMA"]["metrics"]["RMSE"]
    lstm_rmse  = results["LSTM"]["metrics"]["RMSE"]
    winner     = "ARIMA" if arima_rmse < lstm_rmse else "LSTM"
    diff       = abs(arima_rmse - lstm_rmse)

    st.markdown("---")
    st.markdown(f"""
    <div class="winner-box">
        🏆 Best model on this dataset: <span style="color:#1565C0">{winner}</span>
        &nbsp;(RMSE difference: {diff:.3f})
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    > **Note:** ARIMA often outperforms LSTM on shorter datasets because LSTM requires
    > more data to learn meaningful patterns. On 5+ years of daily data, LSTM typically wins.
    """)

# ── Download results ─────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 💾 Download Results")

forecast_df = pd.DataFrame({
    "Date":   test.index[:forecast_days],
    "Actual": test.values[:forecast_days],
    **{f"{name}_Forecast": res["forecast"].values[:forecast_days]
       for name, res in results.items()}
})

csv = forecast_df.to_csv(index=False)
st.download_button(
    label     = "⬇ Download Forecast CSV",
    data      = csv,
    file_name = f"{ticker}_forecasts.csv",
    mime      = "text/csv"
)
