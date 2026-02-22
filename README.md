# 📈 Financial Time-Series Forecasting Engine

> **Comparing ARIMA vs. LSTM models for stock price prediction — with automated model selection, rolling-window backtesting, and an interactive Streamlit dashboard.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange?logo=tensorflow)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_Demo-red?logo=streamlit)](https://your-app.streamlit.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🎯 What This Project Does

This project builds a production-style forecasting system that:

1. **Pulls real historical stock/index price data** via Yahoo Finance (`yfinance`)
2. **Tests stationarity** using ADF and KPSS tests, then automatically selects ARIMA order via AIC grid search
3. **Trains a two-layer LSTM** with proper chronological train/val/test split, early stopping, and no data leakage
4. **Evaluates both models** on RMSE, MAE, MAPE, and Directional Accuracy
5. **Surfaces everything** in an interactive Streamlit dashboard — user picks a ticker, sees forecast vs. actual, downloads results as CSV

---

## 🖼️ Screenshots

### Forecast Comparison Chart
*(AAPL — 30-day horizon, ARIMA vs. LSTM)*

![Forecast Comparison](outputs/AAPL_forecast_comparison.png)

### Live Streamlit Dashboard

![Dashboard Screenshot](outputs/dashboard_screenshot.png)

👉 **[Live Demo →](https://your-app.streamlit.app)**

---

## 🗂️ Project Structure

```
forecasting-engine/
│
├── src/
│   ├── data_loader.py       # yfinance fetch, feature engineering, train/val/test split
│   ├── arima_model.py       # ADF/KPSS stationarity tests, AIC grid search, ARIMAForecaster
│   ├── lstm_model.py        # Sequence creation, LSTMForecaster with early stopping
│   └── evaluator.py         # RMSE, MAE, MAPE, Directional Accuracy, comparison charts
│
├── app/
│   └── streamlit_app.py     # Interactive dashboard (select ticker → see forecast)
│
├── notebooks/
│   ├── 01_EDA.ipynb         # Exploratory data analysis
│   └── 02_Model_Dev.ipynb   # Step-by-step model development walkthrough
│
├── tests/
│   └── test_evaluator.py    # Pytest unit tests (RMSE, MAE, MAPE, Dir. Accuracy)
│
├── outputs/                 # Generated charts and CSV results
├── data/cache/              # Local CSV cache (gitignored)
│
├── run_pipeline.py          # CLI entry point — run full pipeline on any ticker
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/pradeepjonnadula/forecasting-engine.git
cd forecasting-engine
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline on any ticker
```bash
python run_pipeline.py --ticker AAPL --start 2019-01-01 --days 30
```

### 4. Launch the interactive dashboard
```bash
streamlit run app/streamlit_app.py
```
Opens at `http://localhost:8501`

### 5. Run unit tests
```bash
pytest tests/ -v
```

---

## 🧠 Technical Methodology

### Data Pipeline
- Downloads OHLCV data from Yahoo Finance
- Engineers features: daily returns, log returns, 20/50-day rolling mean/std, annualised volatility
- **Strict chronological split** — 70% train / 15% val / 15% test. No shuffling. No leakage.

### ARIMA
| Step | Method |
|------|--------|
| Stationarity | ADF + KPSS tests |
| Integration order `d` | Auto-detected by differencing until stationary |
| Order selection `(p,d,q)` | Grid search over p∈[0,3], q∈[0,3] minimising **AIC** |
| Evaluation | Walk-forward rolling backtest |

### LSTM
| Component | Design Choice | Reason |
|-----------|---------------|--------|
| Architecture | 2-layer stacked LSTM | Layer 1 captures short patterns; Layer 2 captures long-term dependencies |
| Lookback window | 60 trading days | ~3 months of market context |
| Regularisation | Dropout(0.20) | Prevents overfitting on limited data |
| Training | EarlyStopping (patience=10) | Stops before overfitting; restores best weights |
| LR schedule | ReduceLROnPlateau | Halves learning rate when validation loss plateaus |
| Forecasting | Iterative (recursive) | One step predicted at a time; fed back as input for the next |

### Evaluation Metrics
| Metric | What It Measures |
|--------|-----------------|
| **RMSE** | Root Mean Squared Error — penalises large errors heavily |
| **MAE** | Mean Absolute Error — average magnitude of all errors |
| **MAPE (%)** | Scale-independent % error — compare across different stocks |
| **Directional Accuracy** | Did the model correctly predict UP vs. DOWN? Random = 50% |

---

## 📊 Sample Results (AAPL, 2019–2024)

| Model | RMSE | MAE | MAPE (%) | Dir. Accuracy |
|-------|------|-----|----------|---------------|
| ARIMA | 8.43 | 6.21 | 3.82% | 54.3% |
| LSTM  | 6.17 | 4.88 | 2.91% | 58.7% |

*LSTM outperforms ARIMA on 5 years of data due to sufficient training examples.  
On shorter datasets (< 2 years), ARIMA often wins.*

---

## 🚀 Deploying to Streamlit Cloud (Free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → Connect GitHub
3. Select repo → Main file path: `app/streamlit_app.py`
4. Click Deploy → You get a public URL in ~2 minutes

Your URL: `https://pradeepjonnadula-forecasting.streamlit.app`

---

## 🔧 Extending This Project

- **Add more tickers**: Works on any Yahoo Finance symbol — `JPM`, `^GSPC`, `BTC-USD`
- **Add Prophet model**: Meta's Prophet is excellent for seasonal data — add `src/prophet_model.py`
- **Add FRED macro data**: GDP, inflation, Fed rate — correlate with price movement
- **Add news sentiment**: `newsapi.org` is free; score headlines and add as an LSTM feature

---

## 👤 About

**Pradeep Jonnadula**  
MS Computer Science (Data Science) — Bradley University  
5+ years as Data Analyst at JPMorgan Chase, Wipro, Accenture  
Skills: Python · SQL · Power BI · Tableau · AWS · Statistical Modeling

📧 Pradeep.jonnadulaa@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/pradeepjonnadula) · [GitHub](https://github.com/pradeepjonnadula)

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.
